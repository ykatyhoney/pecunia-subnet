"""Whether a package copies one that another hotkey committed earlier, decided on CPU before it is evaluated.

A LoRA adapter changes each weight matrix it adapts by dW = scale * B @ A. Packages are compared by their dW, not
by their files: saving the file again, factoring dW into another B and A, padding the rank and reordering its
components all leave dW as it is. Each module's dW is reduced to a small sketch L @ dW @ R, where L and R are
Gaussian matrices drawn from a seed that only this validator knows. Inner products of sketches estimate those of
the dW.

Three measures compare a new package with earlier ones, module by module:
  explained    the share of the new package that a mix of earlier ones reproduces, with any weight of zero or more
               on each of their modules. Scaling a package, or some of its modules, does not change it.
  containment  how much of an earlier package the new one holds: <new, old> / |old|^2. Noise added to a copy does
               not lower it.
  similarity   the cosine of the two, module by module.
A package is a copy when earlier packages explain at least EXPLAINED of it, or when it holds at least CONTAINED of
one earlier package and its similarity with that one is at least SIMILAR. Adapters trained apart stay far below
both.
"""
from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

import numpy as np

from .adapter import LAYER, TENSOR, parse_config, safetensors_header

SKETCH = 16       # rows of L and columns of R: a module's sketch is SKETCH x SKETCH numbers
EXPLAINED = 0.5   # copied when earlier packages explain this share of a package, or more
CONTAINED = 0.5   # copied when it holds this much of one earlier package, or more ...
SIMILAR = 0.15    # ... and its similarity with that one is at least this
MIX = 8           # earlier packages mixed at most: those that explain the most of the new one alone
LEAST = 0.01      # one that explains less than this of the new one alone is left out of the mix
SWEEPS = 200      # passes of the non-negative least squares
CHUNK = 64        # earlier packages compared at a time, to bound memory
VERSION = 1       # of the sketches; sketches of another version are not compared
PACKAGE = re.compile(r"[0-9a-f]{64}")


def gaussian(secret: str, module: str, side: str, shape: tuple) -> np.ndarray:
    """A Gaussian matrix drawn from the secret, the module and the side (L or R). RandomState's stream never
    changes between numpy releases, so stored sketches stay comparable with new ones."""
    seed = hashlib.sha256(f"{VERSION}|{secret}|{module}|{side}".encode()).digest()
    return np.random.RandomState(np.frombuffer(seed, dtype="<u4")).standard_normal(shape)


def matrix(f, base: int, info: dict) -> np.ndarray:
    """One tensor of a safetensors file whose header was checked, as float64."""
    start, end = info["data_offsets"]
    f.seek(base + start)
    raw = f.read(end - start)
    if len(raw) != end - start:
        raise OSError("the weights file ends before its last tensor")
    if info["dtype"] == "BF16":  # the upper half of a float32
        values = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        values = np.frombuffer(raw, dtype="<f2" if info["dtype"] == "F16" else "<f4")
    return values.astype(np.float64).reshape(info["shape"])


def fingerprint(folder: Path, contract, secret: str) -> tuple:
    """The sketches of a package that passed adapter.check: (unit sketches, float16, one row per module the
    contract allows, zero where the package adapts nothing; their norms, float64)."""
    config = parse_config((Path(folder) / "adapter_config.json").read_bytes())
    rank, alpha = config["r"], config["lora_alpha"]
    scale = alpha / (rank ** 0.5 if config.get("use_rslora") is True else rank)
    path = Path(folder) / "adapter_model.safetensors"
    names = sorted(contract.module_shapes)
    rows = contract.num_layers * len(names)
    parts: dict = {}
    for name, info in safetensors_header(path).items():
        match = TENSOR.fullmatch(name)
        layer = LAYER.fullmatch(match["module"]) if match else None
        if layer and layer["name"] in contract.module_shapes and int(layer["index"]) < contract.num_layers:
            row = int(layer["index"]) * len(names) + names.index(layer["name"])
            parts.setdefault(match["module"], {})[match["part"]] = (row, info)
    units, norms = np.zeros((rows, SKETCH * SKETCH), dtype=np.float16), np.zeros(rows)
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        for module, found in sorted(parts.items()):
            if set(found) != {"A", "B"}:
                continue
            (row, a_info), (_, b_info) = found["A"], found["B"]
            a, b = matrix(f, 8 + length, a_info), matrix(f, 8 + length, b_info)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):  # adapter.check refuses such packages
                raise ValueError(f"{module} holds a value that is not a finite number")
            left = gaussian(secret, module, "L", (SKETCH, b.shape[0]))
            right = gaussian(secret, module, "R", (a.shape[1], SKETCH))
            sketch = ((left @ b) * scale) @ (a @ right)
            norm = float(np.linalg.norm(sketch))
            if norm > 0:
                units[row], norms[row] = (sketch / norm).ravel(), norm
    return units, norms


def measures(new: tuple, olds: list) -> tuple:
    """For each earlier package in `olds`: the share of `new` it explains alone, the similarity and the
    containment, as three arrays."""
    units, norms = new[0].astype(np.float32), new[1]
    energy = float(np.sum(norms ** 2))
    alone, similar, contained = [], [], []
    for start in range(0, len(olds), CHUNK):
        part = olds[start:start + CHUNK]
        other = np.stack([o[0] for o in part]).astype(np.float32)
        sizes = np.stack([o[1] for o in part])
        cosines = np.einsum("nmk,mk->nm", other, units).astype(np.float64)
        alone.append(np.maximum(cosines, 0) ** 2 @ norms ** 2 / energy)
        inner, pairs, mass = (cosines * sizes) @ norms, sizes @ norms, np.sum(sizes ** 2, axis=1)
        similar.append(np.divide(inner, pairs, out=np.zeros_like(inner), where=pairs > 0))
        contained.append(np.divide(inner, mass, out=np.zeros_like(inner), where=mass > 0))
    return np.concatenate(alone), np.concatenate(similar), np.concatenate(contained)


def mixed(new: tuple, picked: list) -> float:
    """The share of `new` that a mix of the `picked` packages explains: module by module the most of 2 c.v - v.G.v
    over v >= 0 (G: the products of their unit sketches, c: their cosines with the new one), weighted by the new
    package's energy in the module. Solved by coordinate descent from v = 0, the package explaining most alone
    first: every pass only adds to the share, so it never exceeds the exact value."""
    units = new[0].astype(np.float32)
    other = np.stack([o[0] for o in picked]).astype(np.float32)
    gram = np.einsum("jmk,lmk->mjl", other, other).astype(np.float64)
    cosines = np.einsum("jmk,mk->mj", other, units).astype(np.float64)
    diagonal = np.einsum("mjj->mj", gram)
    usable = diagonal > 0
    weights = np.zeros_like(cosines)
    for _ in range(SWEEPS):
        for j in range(len(picked)):
            rest = cosines[:, j] - np.einsum("ml,ml->m", gram[:, j, :], weights) + diagonal[:, j] * weights[:, j]
            weights[:, j] = np.where(usable[:, j], np.maximum(rest / np.where(usable[:, j], diagonal[:, j], 1.0), 0), 0)
    share = np.clip(2 * np.einsum("mj,mj->m", cosines, weights) - np.einsum("mj,mjl,ml->m", weights, gram, weights),
                    0, 1)
    energy = new[1] ** 2
    return float(share @ energy / energy.sum())


def verdict(new: tuple, earlier: dict) -> dict | None:
    """Whether `new` copies packages in `earlier` (package -> sketches, earliest first): None, or what it copies
    most, {"of", "explained", "containment", "similarity"}."""
    if not earlier or not np.any(new[1] > 0):
        return None
    names = list(earlier)
    alone, similar, contained = measures(new, [earlier[n] for n in names])
    best = [int(i) for i in np.argsort(-alone, kind="stable")[:MIX] if alone[i] >= LEAST]
    explained = mixed(new, [earlier[names[i]] for i in best]) if best else 0.0
    held = [i for i in range(len(names)) if contained[i] >= CONTAINED and similar[i] >= SIMILAR]
    if explained >= EXPLAINED:
        i = best[0]
    elif held:
        i = max(held, key=lambda i: contained[i])  # max() keeps the earliest of equals
    else:
        return None
    return {"of": names[i], "explained": round(explained, 4), "containment": round(float(contained[i]), 4),
            "similarity": round(float(similar[i]), 4)}


class Gate:
    """The copy check of one validator. The sketches of the packages it checked are kept in files under `folder`,
    its decisions in two tables the caller keeps: `prints`, package -> [block, hotkey] of its first commitment,
    and `copies`, package -> the verdict, with "hotkey": the hotkey of the package it copies. Of two commitments
    the earlier is the one with the lower (block, hotkey), the order the validator ranks them by."""

    def __init__(self, folder: Path, contract, secret: str):
        self.contract, self.secret = contract, secret
        self.folder = Path(folder) / hashlib.sha256(f"{VERSION}|{secret}".encode()).hexdigest()[:16]
        self.known: dict = {}  # package -> sketches (or None, if not kept), as read
        self.failures: dict = {}  # package -> checks of it that failed in this process, counted by the caller

    def check(self, prints: dict, copies: dict, package: str, folder: Path, hotkey: str, block: int) -> list:
        """Sketch a package that passed adapter.check (once) and decide whether it copies an earlier package of
        another hotkey. Packages already accepted that it came before are decided again, now with it among the
        earlier ones. Returns the packages found to be copies, this one included if it is one. The tables change
        only once all is decided: if the check raises, they are as they were, and it can be run again."""
        if not PACKAGE.fullmatch(package):
            raise ValueError(f"not a package hash: {package[:80]!r}")
        first = [int(block), hotkey]
        if package in prints:
            if tuple(first) >= tuple(prints[package]):
                return []  # decided already, from an earlier or the same commitment
        else:
            self.keep(package, fingerprint(folder, self.contract, self.secret))
        seen, ruled, found = {**prints, package: first}, dict(copies), []
        later = sorted((tuple(at), p) for p, at in seen.items() if p not in ruled and tuple(at) >= tuple(first))
        for _, name in later:
            sketches = self.load(name)
            if sketches is None:
                continue
            mine = tuple(seen[name])
            earlier = {p: self.load(p) for _, p in sorted((tuple(at), p) for p, at in seen.items())
                       if p != name and p not in ruled and tuple(seen[p]) < mine and seen[p][1] != mine[1]}
            ruling = verdict(sketches, {p: s for p, s in earlier.items() if s is not None})
            if ruling is not None:
                ruled[name] = {**ruling, "hotkey": seen[ruling["of"]][1]}
                found.append(name)
        prints[package] = first
        copies.update((name, ruled[name]) for name in found)
        return found

    def path(self, package: str) -> Path:
        return self.folder / f"{package}.npz"

    def keep(self, package: str, sketches: tuple) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        staging = self.folder / f"{package}.tmp"
        with staging.open("wb") as f:
            np.savez(f, units=sketches[0], norms=sketches[1])
        staging.replace(self.path(package))
        self.known[package] = sketches

    def load(self, package: str) -> tuple | None:
        if package not in self.known:
            rows, found = self.contract.num_layers * len(self.contract.module_shapes), None
            try:
                with np.load(self.path(package), allow_pickle=False) as data:
                    units, norms = data["units"], data["norms"]
                if (units.shape == (rows, SKETCH * SKETCH) and units.dtype == np.float16 and norms.shape == (rows,)
                        and norms.dtype == np.float64 and np.isfinite(units).all() and np.isfinite(norms).all()):
                    found = (units, norms)
            except (OSError, ValueError, KeyError):
                pass
            self.known[package] = found
        return self.known[package]
