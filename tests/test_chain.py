"""Tests for BittensorChain against a stand-in for the bittensor 11 SDK (which has no Windows build)."""
import sys
from types import SimpleNamespace

from pecunia.chain import BittensorChain, Commitment, Neuron


class Metagraph:
    def __init__(self, neurons, owner_hotkey):
        self.neurons, self.owner_hotkey = neurons, owner_hotkey

    def by_hotkey(self, hotkey):
        return next((n for n in self.neurons if n.hotkey == hotkey), None)


def neuron(uid, hotkey, commitment=None):
    return SimpleNamespace(uid=uid, hotkey=hotkey, total_stake=SimpleNamespace(amount=1.5), validator_permit=False,
                           block_at_registration=5, commitment=commitment)


def connected(metagraph, since=None, limit=100, hotkey="me") -> BittensorChain:
    """A BittensorChain whose SDK serves `metagraph`, with `since` blocks since this hotkey last set weights."""
    async def get_metagraph(netuid, commitments=True):
        return metagraph

    async def rate_limit(netuid):
        return limit

    async def blocks_since(netuid, uid):
        return since

    client = SimpleNamespace(subnets=SimpleNamespace(metagraph=get_metagraph),
                             hyperparameters=SimpleNamespace(weights_rate_limit=rate_limit),
                             epochs=SimpleNamespace(blocks_since_last_update=blocks_since))

    class Subtensor:
        def __init__(self, network):
            pass

        async def __aenter__(self):
            return client

        async def __aexit__(self, *exc):
            return False

    chain = object.__new__(BittensorChain)  # skips opening a wallet
    chain.bt, chain.network, chain.netuid, chain.hotkey = SimpleNamespace(Subtensor=Subtensor), "test", 7, hotkey
    chain._metagraph, chain._fetched = None, 0.0
    return chain


def test_a_wallet_without_a_public_hotkey_file(monkeypatch):
    class Wallet:
        hotkey = SimpleNamespace(ss58_address="5Legacy")

        def __init__(self, name, hotkey, path):
            pass

        @property
        def hotkeypub(self):
            raise FileNotFoundError("hotkeys/defaultpub.txt")

    monkeypatch.setitem(sys.modules, "bittensor", SimpleNamespace(Wallet=Wallet))
    assert BittensorChain("test", 7, "miner", "default", "~/.bittensor/wallets").hotkey == "5Legacy"


def test_neurons_and_commitments():
    chain = connected(Metagraph([neuron(0, "owner"), neuron(3, "me", SimpleNamespace(data="x", block=9))], "owner"))
    assert chain.neurons()[1] == Neuron(3, "me", 1.5, False, 5)
    assert chain.commitments() == [Commitment("me", "x", 9)]


def test_the_owner_is_found_by_hotkey():
    assert connected(Metagraph([neuron(3, "me"), neuron(0, "owner")], "owner")).owner_uid() == 0
    assert connected(Metagraph([neuron(3, "me")], "owner")).owner_uid() is None  # the owner holds no uid


def test_the_weights_rate_limit():
    registered = Metagraph([neuron(0, "owner"), neuron(3, "me")], "owner")
    assert connected(registered, since=None).can_set_weights()  # never set weights
    assert not connected(registered, since=50).can_set_weights()
    assert connected(registered, since=150).can_set_weights()
    assert not connected(Metagraph([neuron(0, "owner")], "owner")).can_set_weights()  # this hotkey holds no uid


def test_an_endpoint_is_reached_instead_of_the_networks_default(monkeypatch):
    class Wallet:
        hotkeypub = SimpleNamespace(ss58_address="5Me")

        def __init__(self, name, hotkey, path):
            pass

    monkeypatch.setitem(sys.modules, "bittensor", SimpleNamespace(Wallet=Wallet))
    assert BittensorChain("finney", 7, "v", "default", "~", "ws://node:9944").network == "ws://node:9944"
    assert BittensorChain("finney", 7, "v", "default", "~").network == "finney"


def test_the_reason_weights_cannot_be_set_is_logged(caplog):
    with caplog.at_level("INFO", logger="pecunia.chain"):
        connected(Metagraph([neuron(0, "owner")], "owner")).can_set_weights()
        connected(Metagraph([neuron(3, "me")], "owner"), since=40).can_set_weights()
    assert "holds no uid" in caplog.text and "again in 60 blocks" in caplog.text


# --- contract-v2: the clock and the past ----------------------------------------------------------------------

def test_the_fake_chain_keeps_a_clock_and_a_past(tmp_path):
    from pecunia.chain import FakeChain
    chain = FakeChain(tmp_path / "chain.json", hotkey="alice")
    chain.data.update(block=100, genesis=1_000_000)
    chain.add_neuron(Neuron(1, "alice", 0.0, False, 5))
    chain.add_neuron(Neuron(2, "bob", 0.0, False, 150))
    chain.commit("first")
    chain.data["block"] = 200
    chain.commit("second")
    chain.data["commitments"]["bob"] = {"data": "written straight into the file", "block": 180}
    chain.save()
    chain = FakeChain(tmp_path / "chain.json", hotkey="alice")
    assert (chain.time(), chain.timestamp(100)) == (1_000_000 + 200 * 12, 1_000_000 + 100 * 12)
    assert chain.block_at(1_000_000 + 150 * 12 + 11) == 150 and chain.block_at(1_000_000 + 151 * 12) == 151
    assert chain.block_at(10 ** 12) == 200 and chain.block_at(0) == 0  # never past the head, never below zero
    assert chain.commitments_at(99) == []
    assert chain.commitments_at(150) == [Commitment("alice", "first", 100)]
    assert {c.hotkey: c for c in chain.commitments_at(200)} == {
        "alice": Commitment("alice", "second", 200), "bob": Commitment("bob", "written straight into the file", 180)}
    assert [n.hotkey for n in chain.neurons_at(100)] == ["alice"] and len(chain.neurons_at(150)) == 2


def with_blocks(stamps: dict, metagraphs: dict | None = None) -> BittensorChain:
    """A BittensorChain whose SDK knows these block timestamps (block -> unix seconds) and past metagraphs."""
    from datetime import datetime, timezone
    asked = []

    async def timestamp(block=None):
        block = max(stamps) if block is None else block
        asked.append(block)
        return datetime.fromtimestamp(stamps[block], timezone.utc)

    async def head():
        return max(stamps)

    async def get_metagraph(netuid, block=None, commitments=True):
        return (metagraphs or {}).get(block)

    client = SimpleNamespace(timestamp=timestamp, block=head, subnets=SimpleNamespace(metagraph=get_metagraph))

    class Subtensor:
        def __init__(self, network):
            pass

        async def __aenter__(self):
            return client

        async def __aexit__(self, *exc):
            return False

    chain = object.__new__(BittensorChain)
    chain.bt, chain.network, chain.netuid, chain.hotkey = SimpleNamespace(Subtensor=Subtensor), "test", 7, "me"
    chain._metagraph, chain._fetched, chain.asked = None, 0.0, asked
    return chain


def test_the_block_at_a_time_is_found_by_its_timestamp():
    stamps, clock = {}, 1_000_000
    for block in range(1, 3001):  # mostly 12 seconds apart, with a stall of ten minutes and some slow blocks
        clock += 600 if block == 1500 else 36 if block % 97 == 0 else 12
        stamps[block] = clock
    chain = with_blocks(stamps)
    assert chain.time() == stamps[3000] and chain.timestamp(1234) == stamps[1234]
    for wanted in (1, 2, 700, 1499, 1500, 1501, 2999, 3000):
        assert chain.block_at(stamps[wanted]) == wanted            # exactly on a block
        assert chain.block_at(stamps[wanted] + 5) == wanted        # between two blocks: the earlier one
    assert chain.block_at(stamps[1500] - 1) == 1499                # inside the stall
    assert chain.block_at(stamps[3000] + 10 ** 6) == 3000          # a time still ahead: the head
    chain.asked.clear()
    chain.block_at(stamps[40])
    assert len(chain.asked) < 40                                   # a search, not a walk through every block
    import pytest
    with pytest.raises(RuntimeError, match="as old as"):
        chain.block_at(stamps[1] - 1)


def test_neurons_and_commitments_as_they_stood_at_a_block():
    then = Metagraph([neuron(3, "me", SimpleNamespace(data="old", block=40)), neuron(4, "gone")], "owner")
    chain = with_blocks({50: 600, 60: 720}, {50: then})
    assert chain.commitments_at(50) == [Commitment("me", "old", 40)]
    assert [n.hotkey for n in chain.neurons_at(50)] == ["me", "gone"]
    import pytest
    with pytest.raises(RuntimeError, match="did not exist"):
        chain.neurons_at(60)
