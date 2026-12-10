"""What the miner and validator need from the chain, behind one small interface.

BittensorChain talks to a real network through the bittensor 11 SDK; FakeChain keeps the same
state in a JSON file, for tests and dry runs without a chain.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from . import VERSION_KEY, status as statuses

log = logging.getLogger(__name__)
BLOCK_SECONDS = 12  # the chain's target block time: only used to guess where to start a search


@dataclass(frozen=True)
class Neuron:
    uid: int
    hotkey: str
    stake: float
    validator_permit: bool
    registered_block: int


@dataclass(frozen=True)
class Commitment:
    hotkey: str
    data: str
    block: int  # block of the hotkey's latest commitment; every new commitment resets it


class Chain(Protocol):
    hotkey: str  # ss58 address of this wallet's hotkey

    def block(self) -> int: ...
    def neurons(self) -> list[Neuron]: ...
    def commitments(self) -> list[Commitment]: ...
    def owner_uid(self) -> int | None: ...
    def owner_uids(self) -> set[int]: ...                       # the owner hotkey's uid and those on the owner's coldkey
    def commit(self, data: str) -> None: ...
    def can_set_weights(self) -> bool: ...
    def set_weights(self, weights: dict[int, float]) -> None: ...
    def sign_status(self, body: dict) -> str: ...               # the hotkey's signature of a status heartbeat
    # contract-v2: rounds follow the chain's clock, and a round's entries are read as they stood at its deadline.
    def time(self) -> int: ...                                  # unix seconds of the latest block
    def timestamp(self, block: int) -> int: ...                 # unix seconds of that block
    def block_at(self, timestamp: int) -> int: ...              # the last block at or before that time
    def neurons_at(self, block: int) -> list[Neuron]: ...
    def commitments_at(self, block: int) -> list[Commitment]: ...


class BittensorChain:
    """One subnet on a Bittensor network, reached through `endpoint` (a ws:// node) if given, else through the
    network's default endpoint. The SDK runs on Linux and macOS only (no Windows build)."""

    _past: tuple = (None, None)  # (block, metagraph) of the last metagraph_at() read

    def __init__(self, network: str, netuid: int, wallet_name: str | None, wallet_hotkey: str | None,
                 wallet_path: str | None, endpoint: str | None = None, hotkey_address: str | None = None):
        """With `hotkey_address` and no wallet name the chain is read-only: it knows whose view it reads (the
        validator's own uid, its rate limit) but holds no key, and commit and set_weights refuse. A validator
        started with --signer runs so, and the key stays with the signer process (pecunia/signer.py)."""
        import bittensor as bt

        self.bt, self.network, self.netuid = bt, endpoint or network, netuid
        self._metagraph, self._fetched = None, 0.0
        if wallet_name is None:
            if not hotkey_address:
                raise ValueError("a read-only chain needs the hotkey's address")
            self.wallet, self.hotkey = None, hotkey_address
            return
        self.wallet = bt.Wallet(name=wallet_name, hotkey=wallet_hotkey, path=wallet_path)
        try:
            self.hotkey = self.wallet.hotkeypub.ss58_address
        except FileNotFoundError:  # older wallets have no public hotkey file; the SDK falls back the same way
            self.hotkey = self.wallet.hotkey.ss58_address

    def _call(self, work):
        """Run `await work(client)` on a fresh connection; a validator pass makes only a few calls."""
        async def run():
            async with self.bt.Subtensor(self.network) as client:
                return await work(client)
        return asyncio.run(run())

    def metagraph(self):
        """The subnet's neurons and commitments, read at one block; reused for a few seconds."""
        if self._metagraph is None or time.monotonic() - self._fetched > 10:
            metagraph = self._call(lambda client: client.subnets.metagraph(self.netuid))
            if metagraph is None:
                raise RuntimeError(f"subnet {self.netuid} does not exist on {self.network}")
            self._metagraph, self._fetched = metagraph, time.monotonic()
        return self._metagraph

    def block(self) -> int:
        return self._call(lambda client: client.block())

    def neurons(self) -> list[Neuron]:
        return [Neuron(n.uid, n.hotkey, float(n.total_stake.amount), bool(n.validator_permit), n.block_at_registration)
                for n in self.metagraph().neurons]

    def commitments(self) -> list[Commitment]:
        return [Commitment(n.hotkey, n.commitment.data, n.commitment.block)
                for n in self.metagraph().neurons if n.commitment is not None]

    def owner_uid(self) -> int | None:
        metagraph = self.metagraph()
        owner = metagraph.by_hotkey(metagraph.owner_hotkey)
        return owner.uid if owner is not None else None

    def owner_uids(self) -> set[int]:
        """The uids the chain counts as the subnet owner's: the owner hotkey's, and every uid whose hotkey belongs to
        the owner's coldkey."""
        metagraph = self.metagraph()
        return {n.uid for n in metagraph.neurons
                if n.hotkey == metagraph.owner_hotkey or n.coldkey == metagraph.owner_coldkey}

    def time(self) -> int:
        return int(self._call(lambda client: client.timestamp()).timestamp())

    def timestamp(self, block: int) -> int:
        return int(self._call(lambda client: client.timestamp(block)).timestamp())

    def block_at(self, timestamp: int) -> int:
        """The last block whose timestamp is at or before `timestamp`; the latest block if that time is still ahead.

        Found by bisection on block timestamps, starting from a guess at BLOCK_SECONDS per block, on one connection.
        """
        async def search(client):
            seen: dict = {}

            async def stamp(block: int) -> float:
                if block not in seen:
                    seen[block] = (await client.timestamp(block)).timestamp()
                return seen[block]

            high = await client.block()
            if await stamp(high) <= timestamp:
                return high
            low = max(1, high - int((await stamp(high) - timestamp) // BLOCK_SECONDS) - 1)
            step = 16
            while low > 1 and await stamp(low) > timestamp:  # blocks can be slower than the target, never faster
                high, low, step = low, max(1, low - step), step * 2
            if await stamp(low) > timestamp:
                raise RuntimeError(f"no block of {self.network} is as old as timestamp {timestamp}")
            while high - low > 1:  # stamp(low) <= timestamp < stamp(high)
                middle = (low + high) // 2
                if await stamp(middle) <= timestamp:
                    low = middle
                else:
                    high = middle
            return low
        return self._call(search)

    def metagraph_at(self, block: int):
        """The subnet as it stood at a past block. The node must still hold that block's state: a round's
        deadline is minutes old when it is read, and an archive node holds everything."""
        if self._past[0] != block:
            metagraph = self._call(lambda client: client.subnets.metagraph(self.netuid, block))
            if metagraph is None:
                raise RuntimeError(f"subnet {self.netuid} did not exist on {self.network} at block {block}")
            self._past = (block, metagraph)
        return self._past[1]

    def neurons_at(self, block: int) -> list[Neuron]:
        return [Neuron(n.uid, n.hotkey, float(n.total_stake.amount), bool(n.validator_permit), n.block_at_registration)
                for n in self.metagraph_at(block).neurons]

    def commitments_at(self, block: int) -> list[Commitment]:
        return [Commitment(n.hotkey, n.commitment.data, n.commitment.block)
                for n in self.metagraph_at(block).neurons if n.commitment is not None]

    def _signing(self) -> None:
        if self.wallet is None:
            raise RuntimeError("this chain is read-only: commitments and weights go through the signer")

    def commit(self, data: str) -> None:
        self._signing()
        payload = data.encode()
        call = self.bt.calls.Commitments.set_commitment(netuid=self.netuid,
                                                        info={"fields": [{f"Raw{len(payload)}": payload}]})
        # Commitments are signed by the hotkey; the SDK's default signer is the coldkey.
        result = self._call(lambda client: client.submit_call(call, self.wallet, signer="hotkey",
                                                              wait_for_finalization=False))
        result.raise_for_failure()

    def can_set_weights(self) -> bool:
        async def check(client):
            metagraph = await client.subnets.metagraph(self.netuid, commitments=False)
            me = metagraph.by_hotkey(self.hotkey) if metagraph is not None else None
            if me is None:
                log.warning("weights not set: hotkey %s holds no uid on subnet %d", self.hotkey, self.netuid)
                return False
            limit = await client.hyperparameters.weights_rate_limit(self.netuid)
            since = await client.epochs.blocks_since_last_update(self.netuid, me.uid)
            if since is not None and since < limit:
                log.info("weights not set: the rate limit allows them again in %d blocks", limit - since)
                return False
            return True
        return self._call(check)

    def set_weights(self, weights: dict[int, float]) -> None:
        self._signing()
        # Blocks until included and raises bittensor.ChainError on failure; handles commit-reveal itself.
        self.bt.set_weights(self.netuid, weights, wallet=self.wallet, version_key=VERSION_KEY,
                            network=self.network, retries=2)

    def sign_status(self, body: dict) -> str:
        """The hotkey's signature of a status heartbeat (pecunia/status.py), and of nothing else."""
        self._signing()
        if not statuses.check(body) or body["hotkey"] != self.hotkey:
            raise ValueError("only a status heartbeat of this hotkey is signed")
        return "0x" + bytes(self.wallet.hotkey.sign(statuses.message(body))).hex()


class FakeChain:
    """A chain kept in a JSON file: {"block", "neurons", "commitments", "owner_uid", "weights", "weights_block"}, and
    optionally "owner_coldkey_uids": the other uids whose hotkeys belong to the owner's coldkey.

    For contract-v2 it also keeps a clock and a past: block b has the timestamp "genesis" + b x "block_seconds"
    (0 and 12 unless the file says otherwise), and "history" lists every commitment made through commit(), so
    commitments_at() can answer for an earlier block. Neurons have no history: neurons_at() returns those
    registered by that block that are still there."""

    def __init__(self, path: Path, hotkey: str = "validator"):
        self.path, self.hotkey = Path(path), hotkey
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
            "block": 0, "neurons": [], "commitments": {}, "owner_uid": None, "weights": {}, "weights_block": None}

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")

    def block(self) -> int:
        return self.data["block"]

    def neurons(self) -> list[Neuron]:
        return [Neuron(**n) for n in self.data["neurons"]]

    def add_neuron(self, neuron: Neuron) -> None:
        self.data["neurons"] = [n for n in self.data["neurons"] if n["uid"] != neuron.uid] + [asdict(neuron)]
        self.save()

    def commitments(self) -> list[Commitment]:
        return [Commitment(hotkey, c["data"], c["block"]) for hotkey, c in self.data["commitments"].items()]

    def owner_uid(self) -> int | None:
        return self.data.get("owner_uid")

    def owner_uids(self) -> set[int]:
        owner = self.data.get("owner_uid")
        return set(self.data.get("owner_coldkey_uids", [])) | ({owner} if owner is not None else set())

    def commit(self, data: str) -> None:
        self.data["commitments"][self.hotkey] = {"data": data, "block": self.block()}
        self.data.setdefault("history", []).append({"hotkey": self.hotkey, "data": data, "block": self.block()})
        self.save()

    def timestamp(self, block: int) -> int:
        return int(self.data.get("genesis", 0) + block * self.data.get("block_seconds", BLOCK_SECONDS))

    def time(self) -> int:
        return self.timestamp(self.block())

    def block_at(self, timestamp: int) -> int:
        block = int((timestamp - self.data.get("genesis", 0)) // self.data.get("block_seconds", BLOCK_SECONDS))
        return max(0, min(block, self.block()))

    def neurons_at(self, block: int) -> list[Neuron]:
        return [n for n in self.neurons() if n.registered_block <= block]

    def commitments_at(self, block: int) -> list[Commitment]:
        latest: dict = {}
        for item in self.data.get("history", []):
            if item["block"] <= block:
                latest[item["hotkey"]] = Commitment(item["hotkey"], item["data"], item["block"])
        for hotkey, c in self.data["commitments"].items():  # written straight into the file, without commit()
            if c["block"] <= block and (hotkey not in latest or latest[hotkey].block <= c["block"]):
                latest[hotkey] = Commitment(hotkey, c["data"], c["block"])
        return list(latest.values())

    def can_set_weights(self) -> bool:
        return True

    def set_weights(self, weights: dict[int, float]) -> None:
        self.data["weights"] = {str(uid): w for uid, w in sorted(weights.items())}
        self.data["weights_block"] = self.block()
        self.save()

    def sign_status(self, body: dict) -> str:
        """Stands in for the hotkey's signature of a status heartbeat: 64 bytes that depend on the body."""
        if not statuses.check(body) or body["hotkey"] != self.hotkey:
            raise ValueError("only a status heartbeat of this hotkey is signed")
        return "0x" + hashlib.sha512(statuses.message(body)).hexdigest()


class ChainMismatch(RuntimeError):
    """Two nodes of the same network disagree about the chain's past: one of them is wrong, or lying."""


class CheckedChain:
    """A chain whose reads of the past are confirmed by a second node before they are used.

    What a contract-v2 round is built on comes from those reads: the block at the deadline, the commitments and
    stakes as they stood then, and the report hashes at the report time. A node that lies about them could move
    the deadline, add or drop entries, or hide reports. Reads of the present (the latest block, the current
    commitments) and every write go to `primary` alone; the second node may lag behind, and a pass in which it
    cannot confirm a read fails and is tried again."""

    def __init__(self, primary, second):
        self.primary, self.second = primary, second
        self.hotkey = primary.hotkey

    def __getattr__(self, name):  # block, neurons, commitments, owner_uid(s), the writes and signatures, time
        return getattr(self.primary, name)

    def _same(self, what: str, mine, theirs):
        if mine != theirs:
            raise ChainMismatch(f"the two chain nodes disagree about {what}: check both, and the network they are on")
        return mine

    def timestamp(self, block: int) -> int:
        return self._same(f"the time of block {block}", self.primary.timestamp(block), self.second.timestamp(block))

    def block_at(self, timestamp: int) -> int:
        block = self.primary.block_at(timestamp)
        if self.second.block() <= block:
            raise ChainMismatch(f"the second chain node has not reached block {block + 1} yet; trying again later")
        # The same last block at or before that time: both nodes agree on its time and on the next block's.
        if not self.timestamp(block + 1) > timestamp >= self.timestamp(block):
            raise ChainMismatch(f"the two chain nodes disagree about the last block before {timestamp}")
        return block

    def neurons_at(self, block: int) -> list[Neuron]:
        mine, theirs = self.primary.neurons_at(block), self.second.neurons_at(block)
        return self._same(f"the subnet's neurons at block {block}", sorted(mine, key=lambda n: n.uid),
                          sorted(theirs, key=lambda n: n.uid))

    def commitments_at(self, block: int) -> list[Commitment]:
        mine, theirs = self.primary.commitments_at(block), self.second.commitments_at(block)
        return self._same(f"the commitments at block {block}", sorted(mine, key=lambda c: c.hotkey),
                          sorted(theirs, key=lambda c: c.hotkey))
