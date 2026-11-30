"""Tests for HfHub against a stand-in for Hugging Face's HTTP API: no network."""
import hashlib
import json
from types import SimpleNamespace

import pytest

httpx = pytest.importorskip("httpx")

from pecunia import hub as hub_module  # noqa: E402
from pecunia.adapter import check, sha256_file  # noqa: E402
from pecunia.commitment import Submission  # noqa: E402
from pecunia.hub import FetchError, HfHub, git_blob_sha1  # noqa: E402
from tests.helpers import CONTRACT, make_adapter  # noqa: E402

REPO, REVISION = "alice/adapter", "0123456789abcdef0123456789abcdef01234567"
CONFIG, WEIGHTS = "adapter_config.json", "adapter_model.safetensors"
MAX = CONTRACT.max_adapter_bytes


class FakeHub:
    """Hugging Face's API and file downloads for one revision of one repo, served from a local package folder."""

    def __init__(self, folder):
        self.folder, self.requests, self.serve = folder, [], {}
        self.info = {"_id": "1", "id": REPO, "sha": REVISION, "private": False, "gated": False, "disabled": False}
        self.lfs, self.status, self.error, self.garbled = True, {}, None, False

    def entry(self, name):
        data = (self.folder / name).read_bytes()
        item = {"type": "file", "oid": git_blob_sha1(data), "size": len(data), "path": name}
        if name == WEIGHTS and self.lfs:
            item["lfs"] = {"oid": hashlib.sha256(data).hexdigest(), "size": len(data), "pointerSize": 134}
        return item

    def handler(self, request):
        self.requests.append(request)
        path = request.url.path
        if self.error is not None:
            raise self.error
        for prefix, code in self.status.items():
            if path.startswith(prefix):
                return httpx.Response(code)
        if path == f"/api/models/{REPO}/revision/{REVISION}":
            return httpx.Response(200, content=b"<html>") if self.garbled else httpx.Response(200, json=self.info)
        if path == f"/api/models/{REPO}/paths-info/{REVISION}":
            wanted = json.loads(request.content)["paths"]
            return httpx.Response(200, json=[self.entry(n) for n in wanted if (self.folder / n).is_file()])
        if path.startswith(f"/{REPO}/resolve/{REVISION}/"):
            return httpx.Response(307, headers={"location": f"/cdn/{path.rsplit('/', 1)[1]}"})
        if path.startswith("/cdn/"):
            name = path.rsplit("/", 1)[1]
            return httpx.Response(200, content=self.serve.get(name, (self.folder / name).read_bytes()))
        return httpx.Response(404)

    def fetched(self, name):
        return [r for r in self.requests if r.url.path.endswith(f"/{name}")]


@pytest.fixture
def remote(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "http://hub.test")
    folder = make_adapter(tmp_path / "remote", fill=1)
    fake = FakeHub(folder)
    hub = HfHub(transport=httpx.MockTransport(fake.handler))
    submission = Submission.of(REPO, REVISION, sha256_file(folder / WEIGHTS), "alice")
    return SimpleNamespace(folder=folder, fake=fake, hub=hub, submission=submission, dest=tmp_path / "dest")


def resolve(remote, hotkey="alice", max_bytes=MAX):
    return remote.hub.resolve(remote.submission, hotkey, max_bytes)


def test_a_package_is_resolved_without_its_weights_then_downloaded(remote):
    package, summary = resolve(remote), check(remote.folder, CONTRACT)
    assert (package.sha256, package.package) == (summary["sha256"], summary["package"])
    assert remote.fake.fetched(WEIGHTS) == []  # the weights' hash comes from the file list
    info = next(r for r in remote.fake.requests if "/revision/" in r.url.path)
    assert info.url.params.get_list("expand") == ["sha", "private", "gated", "disabled"]  # no README metadata
    folder = remote.hub.download(remote.submission, package, remote.dest)
    assert check(folder, CONTRACT)["package"] == package.package


def test_readme_metadata_in_a_reply_is_ignored(remote):
    remote.fake.info["cardData"] = {"ignore_metadata_errors": True, "model-index": [{"results": [{"source": "x"}]}]}
    assert resolve(remote).sha256 == sha256_file(remote.folder / WEIGHTS)


def test_weights_stored_in_git_are_hashed_while_resolving(remote):
    remote.fake.lfs = False
    assert resolve(remote).sha256 == sha256_file(remote.folder / WEIGHTS)


@pytest.mark.parametrize("answer, transient, message", [
    (401, False, "not publicly readable"),
    (404, False, "not publicly readable"),
    (400, False, "HTTP 400"),
    (429, True, "HTTP 429"),
    (503, True, "HTTP 503"),
    (httpx.ConnectTimeout("timed out"), True, "ConnectTimeout"),
    (httpx.RemoteProtocolError("peer closed the connection"), True, "RemoteProtocolError"),
    ("garbled", True, "unreadable reply"),
], ids=["401", "404", "400", "429", "503", "timeout", "dropped", "garbled"])
def test_only_failures_that_may_pass_are_retried(remote, answer, transient, message):
    if isinstance(answer, int):
        remote.fake.status["/api/"] = answer
    elif isinstance(answer, Exception):
        remote.fake.error = answer
    else:
        remote.fake.garbled = True
    with pytest.raises(FetchError, match=message) as caught:
        resolve(remote)
    assert caught.value.transient is transient


@pytest.mark.parametrize("change, message", [
    (lambda r: r.fake.info.update(sha="f" * 40), "is not a commit"),
    (lambda r: r.fake.info.update(private=True), "is not public"),
    (lambda r: r.fake.info.update(gated="auto"), "is not public"),
    (lambda r: (r.folder / CONFIG).write_text(json.dumps({"notes": "x" * (64 << 10)})), "the limit is 65536"),
    (lambda r: (r.folder / CONFIG).unlink(), "lacks adapter_config.json"),
    (lambda r: (r.folder / CONFIG).write_text("[1, 2]"), "not a JSON object"),
], ids=["moved", "private", "gated", "big-config", "no-config", "bad-config"])
def test_what_the_commitment_does_not_name_is_refused(remote, change, message):
    change(remote)
    with pytest.raises(FetchError, match=message) as caught:
        resolve(remote)
    assert not caught.value.transient and remote.fake.fetched(WEIGHTS) == []


def test_replays_and_oversized_weights_are_refused_before_downloading(remote):
    with pytest.raises(FetchError, match="does not match the committed hash"):
        resolve(remote, hotkey="mallory")
    with pytest.raises(FetchError, match="the limit is 1024"):
        resolve(remote, max_bytes=1024)
    assert remote.fake.fetched(WEIGHTS) == [] and remote.fake.fetched(CONFIG) == []


def test_broken_downloads_are_retried(remote, monkeypatch):
    package, data = resolve(remote), (remote.folder / WEIGHTS).read_bytes()
    for served, message in ((data[:-1] + b"x", "does not match the revision"), (data[:-1], r"\d+ of \d+ bytes"),
                            (data + b"x", "more than")):
        remote.fake.serve[WEIGHTS] = served
        with pytest.raises(FetchError, match=message) as caught:
            remote.hub.download(remote.submission, package, remote.dest)
        assert caught.value.transient
    remote.fake.serve = {}
    monkeypatch.setattr(hub_module, "DOWNLOAD_SECONDS", -1)
    with pytest.raises(FetchError, match="too slow") as caught:
        remote.hub.download(remote.submission, package, remote.dest)
    assert caught.value.transient
    monkeypatch.setattr(hub_module, "DOWNLOAD_SECONDS", 900)
    remote.fake.error = httpx.ReadTimeout("read timed out")
    with pytest.raises(FetchError, match="ReadTimeout") as caught:
        remote.hub.download(remote.submission, package, remote.dest)
    assert caught.value.transient


class Api:
    """Stands in for huggingface_hub.HfApi when uploading."""

    def __init__(self, existing):
        self.existing, self.calls = existing, []

    def repo_exists(self, repo):
        return self.existing

    def create_repo(self, repo, **kwargs):
        self.calls.append(("create", kwargs.get("private")))

    def upload_folder(self, **kwargs):
        self.calls.append(("upload", sorted(kwargs["allow_patterns"])))
        return SimpleNamespace(oid="f" * 40)


@pytest.mark.parametrize("existing", [False, True])
def test_uploads_only_go_to_a_new_private_repo(tmp_path, monkeypatch, existing):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    api = Api(existing)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token=None: api)
    adapter = make_adapter(tmp_path / "a")
    if existing:
        with pytest.raises(ValueError, match="already exists"):
            HfHub(token="hf_test").upload(adapter, REPO)
        assert api.calls == []
    else:
        assert HfHub(token="hf_test").upload(adapter, REPO) == "f" * 40
        assert api.calls == [("create", True), ("upload", sorted(hub_module.ALLOWED))]


def test_failures_on_the_validators_side_are_retried(remote, tmp_path):
    class NoClient(HfHub):
        def new_client(self):
            raise ImportError("Using SOCKS proxy, but the 'socksio' package is not installed")

    with pytest.raises(FetchError, match="no HTTP client") as caught:
        NoClient().resolve(remote.submission, "alice", MAX)
    assert caught.value.transient
    package = resolve(remote)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where a folder should be")
    with pytest.raises(FetchError, match="local error") as caught:
        remote.hub.download(remote.submission, package, blocked / "adapter")
    assert caught.value.transient


def test_api_replies_are_bounded(remote, monkeypatch):
    monkeypatch.setattr(hub_module, "RESOLVE_SECONDS", -1)
    with pytest.raises(FetchError, match="model info: too slow") as caught:
        resolve(remote)
    assert caught.value.transient
    monkeypatch.setattr(hub_module, "RESOLVE_SECONDS", 120)
    remote.fake.info["padding"] = "x" * (hub_module.API_BYTES + 1)
    with pytest.raises(FetchError, match="reply longer than") as caught:
        resolve(remote)
    assert caught.value.transient


def test_the_deadline_holds_against_a_server_answering_a_byte_at_a_time(monkeypatch):
    import socket
    import threading
    import time

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    stop = threading.Event()

    def trickle():
        connection, _ = server.accept()
        with connection:
            for byte in b"HTTP/1.1 200 OK\r\nX-Slow: " + b"x" * 1000:
                if stop.is_set():
                    return
                try:
                    connection.sendall(bytes([byte]))
                except OSError:
                    return
                time.sleep(0.2)

    threading.Thread(target=trickle, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.getsockname()[1]}")
    monkeypatch.setattr(hub_module, "RESOLVE_SECONDS", 1)
    hub = HfHub()
    started = time.monotonic()
    try:
        with pytest.raises(FetchError, match="too slow") as caught:
            hub.resolve(Submission.of(REPO, REVISION, "ab" * 32, "alice"), "alice", MAX)
    finally:
        stop.set()
        server.close()
    assert caught.value.transient and time.monotonic() - started < 5  # the head alone would take minutes


def test_a_probe_tells_whether_a_package_can_still_be_downloaded(remote, monkeypatch):
    package = resolve(remote)
    remote.hub.probe(remote.submission, package)                 # the weights are being served: no error
    assert remote.fake.fetched(CONFIG) != [] and not remote.dest.exists()   # nothing is kept of a probe
    monkeypatch.setattr(hub_module, "PROBE_BYTES", 1 << 30)
    remote.fake.serve[WEIGHTS] = b"cut short"                    # fewer bytes than the file has
    with pytest.raises(FetchError, match="9 of") as caught:
        remote.hub.probe(remote.submission, package)
    assert caught.value.transient
    remote.fake.status["/cdn/"] = 503                            # an outage looks like this: it may pass
    with pytest.raises(FetchError, match="HTTP 503") as caught:
        remote.hub.probe(remote.submission, package)
    assert caught.value.transient
    remote.fake.status["/cdn/"] = 404                            # a repo that is gone does not
    with pytest.raises(FetchError, match="not publicly readable") as caught:
        remote.hub.probe(remote.submission, package)
    assert not caught.value.transient
