"""The signer: the only process that holds the validator's hotkey, reached by the validator over a Unix socket."""
import importlib.util
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from pecunia import contract as contracts, signer
from pecunia.chain import BittensorChain, ChainMismatch, CheckedChain, FakeChain, Neuron
from tests.helpers import make_adapter

ROOT = Path(__file__).resolve().parents[1]


def load(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def daily_contract(monkeypatch):
    """The validators here follow contract-v1.1: the command line defaults to it."""
    monkeypatch.setattr(contracts, "DEFAULT_PATH", contracts.V1_PATH)


@pytest.fixture
def serving(tmp_path):
    """A signer serving a fake chain on a socket in a thread; yields (socket path, chain file)."""
    chain = FakeChain(tmp_path / "chain.json")
    chain.add_neuron(Neuron(1, "alice", 0.0, False, 1))
    chain.add_neuron(Neuron(5, "validator", 100.0, True, 1))
    chain.save()
    path = tmp_path / "s.sock"
    server = signer.Server(path, load("neurons/signer.py").FreshFakeChain(chain.path, "validator"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield path, chain.path
    server.shutdown()
    server.server_close()


def test_the_signer_sets_weights(serving):
    path, chain_path = serving
    client = signer.Client(path)
    assert client.call("hotkey") == "validator" and client.call("can_set_weights") is True
    client.call("set_weights", weights={"1": 0.25, "5": 0.75})
    assert FakeChain(chain_path).data["weights"] == {"1": 0.25, "5": 0.75}
    assert oct(Path(path).stat().st_mode & 0o777) == "0o660"   # its owner and group only


@pytest.mark.parametrize("op, fields, message", [
    ("commit", {"data": "alice/adapter@" + "1" * 40 + ":" + "2" * 32}, "unknown request"),   # nothing is committed
    ("set_weights", {"weights": {}}, "weights must map"),
    ("set_weights", {"weights": {"-1": 1.0}}, "not an integer"),
    ("set_weights", {"weights": {"1": float("nan")}}, "not a finite number"),
    ("set_weights", {"weights": {"1": -0.5, "2": 1.0}}, "not a finite number"),
    ("set_weights", {"weights": {"1": 0.0}}, "sum to 0"),
    ("sign", {"payload": "anything"}, "unknown request"),
])
def test_the_signer_refuses_anything_else(serving, op, fields, message):
    path, chain_path = serving
    before = FakeChain(chain_path).data
    with pytest.raises(signer.SignerError, match=message):
        signer.Client(path).call(op, **fields)
    assert FakeChain(chain_path).data == before


def test_garbage_and_huge_requests_are_refused(serving):
    import socket
    path, _ = serving
    for payload in (b"not json\n", b"[1, 2]\n", b"{" + b" " * (signer.MAX_REQUEST_BYTES + 10) + b"\n"):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(str(path))
            connection.sendall(payload)
            reply = json.loads(connection.makefile("rb").readline())
        assert reply["ok"] is False


def test_a_validator_with_a_signer_opens_no_wallet(serving, tmp_path, monkeypatch):
    path, chain_path = serving
    validator = load("neurons/validator.py")
    from tests.helpers import make_pool
    manifest = make_pool(tmp_path / "pool")
    hub = tmp_path / "hub"
    chain = FakeChain(chain_path, hotkey="alice")
    chain.data["block"] = 10
    adapter = make_adapter(tmp_path / "a")
    from pecunia.adapter import sha256_file
    from pecunia.commitment import Submission
    from pecunia.hub import LocalHub
    revision = LocalHub(hub).upload(adapter, "alice/adapter")
    chain.commit(Submission.of("alice/adapter", revision, sha256_file(adapter / "adapter_model.safetensors"),
                               "alice").encode())
    moved = FakeChain(chain_path)
    moved.data["block"] = 100
    moved.save()
    assert validator.main(["--netuid", "1", "--benchmark", str(manifest), "--fake-chain", str(chain_path),
                           "--local-hub", str(hub), "--echo-engine", "--once", "--state-dir", str(tmp_path / "state"),
                           "--signer", str(path)]) == 0
    assert FakeChain(chain_path).data["weights"] == {"1": 1.0}        # set by the signer, for the validator

    made = []                                                          # on a real network: a chain without a wallet
    monkeypatch.setattr(validator.chains, "BittensorChain",
                        lambda *a, **k: made.append((a, k)) or FakeChain(chain_path, hotkey=k["hotkey_address"]))
    monkeypatch.setattr(validator.model_files, "verify", lambda *a: 0)
    monkeypatch.setattr(validator, "VLLMEngine", lambda *a: SimpleNamespace())
    validator.main(["--network", "finney", "--netuid", "1", "--benchmark", str(manifest), "--model-dir", str(tmp_path), "--once",
                    "--state-dir", str(tmp_path / "state2"), "--signer", str(path), "--dry-run"])
    assert made and all(a[2:5] == (None, None, None) and k["hotkey_address"] == "validator" for a, k in made)


def test_a_read_only_chain_signs_nothing(monkeypatch):
    monkeypatch.setitem(sys.modules, "bittensor", SimpleNamespace(Wallet=lambda **k: pytest.fail("a wallet was opened")))
    chain = BittensorChain("finney", 7, None, None, None, hotkey_address="5Validator")
    assert chain.hotkey == "5Validator"
    for write in (lambda: chain.commit("report:1:" + "a" * 64), lambda: chain.set_weights({1: 1.0})):
        with pytest.raises(RuntimeError, match="read-only"):
            write()
    with pytest.raises(ValueError):
        BittensorChain("finney", 7, None, None, None)


def test_the_past_is_used_only_where_two_nodes_agree(tmp_path):
    def node(name):
        chain = FakeChain(tmp_path / f"{name}.json")
        chain.data.update(block=1000)
        return chain
    checked = CheckedChain(node("one"), node("two"))
    block = checked.block_at(checked.timestamp(500) + 5)
    assert block == 500 and checked.block_hash(block) == node("one").block_hash(500)
    other = node("four")
    other.data["genesis"] = 1                                          # another chain: other block hashes
    with pytest.raises(ChainMismatch, match="hash of block 500"):
        CheckedChain(node("three"), other).block_hash(500)
    behind = node("five")
    behind.data["block"] = 400
    with pytest.raises(ChainMismatch, match="has not reached"):
        CheckedChain(node("six"), behind).block_at(checked.timestamp(500))
    clock = node("seven")
    clock.data["block_seconds"] = 6                                    # another clock: another block at that time
    with pytest.raises(ChainMismatch):
        CheckedChain(node("eight"), clock).block_at(checked.timestamp(500))


def test_the_signer_leaves_the_contracts_subnet_only_when_told_both_network_and_subnet(tmp_path, monkeypatch):
    cli, made = load("neurons/signer.py"), []

    class Opened(Exception):
        pass

    def opened(network, netuid, *rest):
        made.append((network, netuid))
        raise Opened                                                   # stops before the socket is served

    monkeypatch.setattr(cli.chains, "BittensorChain", opened)
    monkeypatch.setattr(cli.os, "umask", lambda mask: mask)
    shipped = ["--socket", str(tmp_path / "signer.sock"), "--contract", str(ROOT / "contract.json")]
    for alone in (["--network", "finney"], ["--network", "local"], ["--netuid", "5"]):
        with pytest.raises(SystemExit):
            cli.main(shipped + alone)
    assert made == []                                                  # refused before any chain was opened
    for flags, subnet in (([], ("test", 661)), (["--netuid", "661"], ("test", 661)), (["--network", "test"], ("test", 661)),
                          (["--network", "finney", "--netuid", "5"], ("finney", 5))):
        with pytest.raises(Opened):
            cli.main(shipped + flags)
        assert made.pop() == subnet
