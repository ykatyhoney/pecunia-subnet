"""Checking a validator's local copy of the base model against what Hugging Face lists for the pinned revision.

The engine loads the base model from a local folder. A folder downloaded at the right revision and then changed
(a swapped shard, an edited chat template or tokenizer) would give every adapter different scores, and the
revision check in inference.py only reads a metadata file that anyone can edit. This hashes every file the model
is made of and compares it with the Hub's file list: sha256 for files stored in LFS, the git blob id for the rest.

Hashing 17 GB takes a few minutes, so a verified file is remembered with its size, modification time and inode,
together with the Hub's list: a restart re-hashes only what changed, and needs no network if nothing did.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from . import __version__
from .adapter import sha256_file

LISTING_VERSION = 1
NOT_LOADED = (".gitattributes",)          # listed, but never read by the engine
NOT_LOADED_SUFFIXES = (".md",)            # README.md and other notes


class ModelFilesError(RuntimeError):
    """The local base model is not the pinned revision, or cannot be checked."""


def git_blob_sha1(path: Path) -> str:
    h = hashlib.sha1(b"blob %d\0" % Path(path).stat().st_size)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hub_listing(repo: str, revision: str, transport=None, endpoint: str | None = None) -> dict:
    """path -> {"size", "sha256" or None, "oid"} for every file of the revision, read anonymously from the Hub."""
    import httpx
    endpoint = (endpoint or os.environ.get("HF_ENDPOINT", "https://huggingface.co")).rstrip("/")
    url, files = f"{endpoint}/api/models/{repo}/tree/{revision}", {}
    params = {"recursive": "true"}
    with httpx.Client(timeout=30, follow_redirects=True, transport=transport,
                      headers={"user-agent": f"pecunia/{__version__}"}) as client:
        while url:
            reply = client.get(url, params=params)
            if reply.status_code != 200:
                raise ModelFilesError(f"the Hub's file list of {repo}@{revision} answered HTTP {reply.status_code}")
            for item in reply.json():
                if item.get("type") == "file":
                    lfs = item.get("lfs") or {}
                    files[item["path"]] = {"size": item["size"], "sha256": lfs.get("oid"), "oid": item["oid"]}
            url, params = reply.links.get("next", {}).get("url"), None
    if not files:
        raise ModelFilesError(f"the Hub lists no files for {repo}@{revision}")
    return files


def _loaded(path: str) -> bool:
    return path not in NOT_LOADED and not path.endswith(NOT_LOADED_SUFFIXES)


def verify(model_dir: Path, repo: str, revision: str, cache: Path, listing=hub_listing) -> int:
    """Check every file of model_dir the engine may load against the pinned revision; returns how many files were
    hashed now. Raises ModelFilesError if one is missing, differs, or is not part of the revision at all (outside
    the .cache folder `hf download` keeps). `listing(repo, revision)` gives the Hub's file list; it is only asked
    when the cache does not already hold this revision's list."""
    model_dir, cache = Path(model_dir), Path(cache)
    try:
        kept = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = {}
    if kept.get("version") != LISTING_VERSION or kept.get("model") != f"{repo}@{revision}":
        kept = {"version": LISTING_VERSION, "model": f"{repo}@{revision}", "files": None, "verified": {}}
    if kept["files"] is None:
        try:
            kept["files"] = listing(repo, revision)
        except ModelFilesError:
            raise
        except Exception as exc:  # no network, a garbled reply: the model cannot be checked, so it is not used
            raise ModelFilesError(f"the Hub's file list of {repo}@{revision} cannot be read: "
                                  f"{type(exc).__name__}: {str(exc)[:200]}") from None
    files = {path: info for path, info in kept["files"].items() if _loaded(path)}

    present = {p.relative_to(model_dir).as_posix() for p in model_dir.rglob("*")
               if p.is_file() and ".cache" not in p.relative_to(model_dir).parts}
    unexpected = sorted(p for p in present - set(kept["files"]))
    missing = sorted(set(files) - present)
    if unexpected or missing:
        found = [f"missing {missing[:5]}" if missing else "",
                 f"not part of the revision {unexpected[:5]}" if unexpected else ""]
        raise ModelFilesError(f"{model_dir} is not {repo}@{revision}: " + "; ".join(filter(None, found)))
    hashed, verified = 0, {}
    for path, info in sorted(files.items()):
        stat = (model_dir / path).stat()
        mark = [stat.st_size, stat.st_mtime_ns, stat.st_ino]
        if kept["verified"].get(path) == mark:
            verified[path] = mark
            continue
        if stat.st_size != info["size"]:
            raise ModelFilesError(f"{path} has {stat.st_size} bytes; {repo}@{revision} has {info['size']}")
        found = sha256_file(model_dir / path) if info["sha256"] else git_blob_sha1(model_dir / path)
        if found != (info["sha256"] or info["oid"]):
            raise ModelFilesError(f"{path} is not the file of {repo}@{revision}: download that revision again")
        verified[path], hashed = mark, hashed + 1
    kept["verified"] = verified
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
    tmp.replace(cache)
    return hashed
