"""Publishing adapter packages on Hugging Face, and reading them back pinned to one commit.

Miners upload with huggingface_hub and a write token. Validators read anonymously over plain
HTTP: two API replies of a fixed form (the revision's commit and visibility, then the two files'
sizes and hashes) and the two files themselves. Nothing a miner writes elsewhere in the repo, such
as the README's metadata, is ever parsed; every request has a time limit, and downloads have an
overall deadline. Only failures that may pass (timeouts, lost connections, HTTP 429 and 5xx) are
marked transient.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .adapter import MAX_CONFIG_BYTES, REQUIRED, AdapterError, package_hash, parse_config, sha256_file
from .commitment import Submission

CONFIG, WEIGHTS = REQUIRED
ALLOWED = (CONFIG, WEIGHTS, "metadata.json", "README.md")  # uploaded
TIMEOUT = 30            # seconds a request may wait for the Hub without progress
RESOLVE_SECONDS = 120   # for reading one commitment: two API replies and adapter_config.json
DOWNLOAD_SECONDS = 900  # for one package's files, however slowly they arrive
API_BYTES = 1 << 20     # an API reply is never longer
PROBE_BYTES = 1 << 20   # how much of a weights file probe() reads to see that downloads work


class _Enough(Exception):
    """probe() has read what it wanted of a file."""


def git_blob_sha1(data: bytes) -> str:
    """Git's blob id for a file's content, which is what Hugging Face reports for files not stored in LFS."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class FetchError(Exception):
    """A submission cannot be fetched or does not match its commitment. Transient errors are retried later;
    local ones (this machine's disk or HTTP setup) are never the miner's doing; unreadable ones (a private,
    gated or missing repo) may become readable when the miner publishes."""

    def __init__(self, message: str, transient: bool = False, local: bool = False, unreadable: bool = False,
                 status: int | None = None):
        super().__init__(message)
        self.transient, self.local, self.unreadable = transient or local, local, unreadable
        self.status = status  # an HTTP status nobody planned for: it ends the attempt, but proves nothing about the miner


@dataclass(frozen=True)
class Resolved:
    """A commitment's package, read from the Hub without downloading the weights."""
    sha256: str         # adapter_model.safetensors; checked against the commitment
    size: int           # bytes of adapter_model.safetensors
    config_sha256: str  # adapter_config.json as stored
    config_size: int
    package: str        # adapter.package_hash of the weights and the config


def resolved(weights_sha256: str, size: int, config: bytes) -> Resolved:
    try:
        parsed = parse_config(config)
    except AdapterError as exc:
        raise FetchError(f"package: {exc}") from None
    return Resolved(weights_sha256, size, hashlib.sha256(config).hexdigest(), len(config),
                    package_hash(weights_sha256, parsed))


class HfHub:
    """Hugging Face model repos. `token` (or HF_TOKEN) is used for uploads only; reads never send it."""

    def __init__(self, token: str | None = None, transport=None):
        self.token, self.transport = token, transport  # transport: an httpx transport to use instead of the network
        self.endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

    # Miners

    def upload(self, adapter_dir: Path, repo: str, private: bool = True) -> str:
        """Upload the package to a new private repo and return the commit (revision) the upload created."""
        from huggingface_hub import HfApi
        api = HfApi(token=self.token)
        if api.repo_exists(repo):
            raise ValueError(f"{repo} already exists. Use a new repo for each upload: publishing shows a repo's whole "
                             "history, and a public repo would show the new weights before they are committed")
        api.create_repo(repo, repo_type="model", private=private)
        commit = api.upload_folder(repo_id=repo, folder_path=str(adapter_dir), allow_patterns=list(ALLOWED),
                                   commit_message="Pecunia adapter")
        return commit.oid

    def publish(self, repo: str) -> None:
        from huggingface_hub import HfApi
        HfApi(token=self.token).update_repo_settings(repo, private=False)

    def weights_sha256(self, repo: str, revision: str) -> str:
        """The sha256 of adapter_model.safetensors at a revision of the miner's own repo, private or not, read
        with the miner's token. Raises ValueError if the revision cannot be read or does not hold the file.
        A miner checks it before committing: a commitment that names other weights than the repo holds is
        refused by validators, and publishing the repo then gives the weights to whoever commits them first."""
        from huggingface_hub import HfApi
        api = HfApi(token=self.token)
        try:
            found = api.get_paths_info(repo, [WEIGHTS], revision=revision)
            if not found:
                raise ValueError(f"it holds no {WEIGHTS}")
            if found[0].lfs is not None:  # the usual case: the hash is in the file list
                return found[0].lfs.sha256
            with tempfile.TemporaryDirectory() as scratch:  # stored in git itself: fetch it to hash it
                return sha256_file(Path(api.hf_hub_download(repo, WEIGHTS, revision=revision, local_dir=scratch)))
        except Exception as exc:  # no such repo or revision, no access, no network
            raise ValueError(f"{repo}@{revision} cannot be checked: {type(exc).__name__}: {str(exc)[:200]}") from None

    # Validators

    def new_client(self):
        """An HTTP client for one request: the watchdog closes it at the deadline without touching any other."""
        import httpx
        return httpx.Client(timeout=TIMEOUT, follow_redirects=True, transport=self.transport,
                            headers={"user-agent": f"pecunia/{__version__}", "accept-encoding": "identity"})

    @staticmethod
    def _check_status(code: int, what: str) -> None:
        if code == 200:
            return
        if code == 429 or code >= 500:
            raise FetchError(f"{what}: Hugging Face answered HTTP {code}", transient=True)
        if code in (401, 403, 404, 410):
            raise FetchError(f"{what}: not publicly readable (HTTP {code})", unreadable=True)
        raise FetchError(f"{what}: Hugging Face answered HTTP {code}", status=code)

    def _request(self, method: str, url: str, what: str, deadline: float, sink, **kwargs) -> None:
        """Stream one request's body into sink(chunk). A watchdog closes the connection at the deadline, so a
        server that answers a byte at a time cannot hold the request longer, whatever part it is in."""
        try:
            import httpx
            client = self.new_client()
        except Exception as exc:
            raise FetchError(f"{what}: no HTTP client: {type(exc).__name__}: {str(exc)[:200]}", local=True) from None
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            client.close()

        watchdog = threading.Timer(max(0.0, deadline - time.monotonic()), expire)
        watchdog.daemon = True
        watchdog.start()
        try:
            with client, client.stream(method, url, **kwargs) as response:
                self._check_status(response.status_code, what)
                for chunk in response.iter_bytes():  # decoded bytes count against the caps; the watchdog bounds time
                    if time.monotonic() > deadline:
                        raise FetchError(f"{what}: too slow", transient=True)
                    sink(chunk)
        except FetchError:
            raise
        except Exception as exc:
            if expired.is_set():
                raise FetchError(f"{what}: too slow", transient=True) from None
            if isinstance(exc, httpx.HTTPError):  # timeouts, refused or reset connections, protocol errors
                raise FetchError(f"{what}: {type(exc).__name__}: {str(exc)[:200]}", transient=True) from None
            raise
        finally:
            watchdog.cancel()

    def _api(self, method: str, url: str, what: str, deadline: float, **kwargs):
        """The JSON reply of one API request, at most API_BYTES long."""
        body = bytearray()

        def take(chunk: bytes) -> None:
            body.extend(chunk)
            if len(body) > API_BYTES:
                raise FetchError(f"{what}: reply longer than {API_BYTES} bytes", transient=True)
        self._request(method, url, what, deadline, take, **kwargs)
        try:
            return json.loads(bytes(body))
        except (ValueError, RecursionError):
            raise FetchError(f"{what}: unreadable reply", transient=True) from None

    def _stream(self, submission: Submission, name: str, size: int, sink, deadline: float) -> tuple[str, str]:
        """Download one file of the revision into sink(chunk); returns its sha256 and git blob sha1 digests.

        At most `size` bytes are accepted, and it must have exactly that many.
        """
        sha256, sha1, received = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % size), 0

        def take(chunk: bytes) -> None:
            nonlocal received
            received += len(chunk)
            if received > size:
                raise FetchError(f"download of {name}: more than the {size} bytes listed", transient=True)
            sha256.update(chunk)
            sha1.update(chunk)
            sink(chunk)
        self._request("GET", f"{self.endpoint}/{submission.repo}/resolve/{submission.revision}/{name}",
                      f"download of {name}", deadline, take)
        if received != size:
            raise FetchError(f"download of {name}: {received} of {size} bytes", transient=True)
        return sha256.hexdigest(), sha1.hexdigest()

    def resolve(self, submission: Submission, hotkey: str, max_bytes: int) -> Resolved:
        """Read the committed revision's package: check it is public, the files' sizes and that the weights are
        the ones committed (from their LFS hash), and download only adapter_config.json."""
        repo, revision, deadline = submission.repo, submission.revision, time.monotonic() + RESOLVE_SECONDS
        api = f"{self.endpoint}/api/models/{repo}"
        info = self._api("GET", f"{api}/revision/{revision}", "model info", deadline,  # no README metadata in it
                         params=[("expand", "sha"), ("expand", "private"), ("expand", "gated"), ("expand", "disabled")])
        listing = self._api("POST", f"{api}/paths-info/{revision}", "file list", deadline, json={"paths": list(REQUIRED)})
        if not isinstance(info, dict) or not isinstance(listing, list):
            raise FetchError("model info or file list: unexpected reply", transient=True)
        try:
            if info["sha"] != revision:  # a branch can be named like a commit
                raise FetchError(f"{revision} is not a commit of {repo}")
            if info["private"] or info["gated"] or info["disabled"]:
                raise FetchError(f"{repo} is not public", unreadable=True)
            files = {f["path"]: f for f in listing if isinstance(f, dict) and f.get("type") == "file"}
            missing = [name for name in REQUIRED if name not in files]
            if missing:
                raise FetchError(f"the revision lacks {', '.join(missing)}")
            weights, config = files[WEIGHTS], files[CONFIG]
            sizes = {WEIGHTS: (weights["size"], max_bytes), CONFIG: (config["size"], MAX_CONFIG_BYTES)}
            for name, (size, limit) in sizes.items():
                if type(size) is not int or not 0 < size <= limit:
                    raise FetchError(f"{name} is {size} bytes; the limit is {limit}")
            weights_lfs, config_lfs = weights.get("lfs"), config.get("lfs")
            weights_sha256 = weights_lfs["oid"] if weights_lfs else None
            config_expected = config_lfs["oid"] if config_lfs else config["oid"]
        except (KeyError, TypeError, AttributeError):
            raise FetchError("file list: unexpected reply", transient=True) from None

        if weights_sha256 is None:  # a small file stored in git itself: hash it
            weights_sha256, sha1 = self._stream(submission, WEIGHTS, weights["size"], lambda chunk: None, deadline)
            if sha1 != weights.get("oid"):
                raise FetchError("the downloaded adapter_model.safetensors does not match the revision", transient=True)
        if not submission.matches(weights_sha256, hotkey):
            raise FetchError("adapter_model.safetensors at that revision does not match the committed hash")
        data = bytearray()
        sha256, sha1 = self._stream(submission, CONFIG, config["size"], data.extend, deadline)
        if config_expected not in (sha256, sha1):
            raise FetchError("the downloaded adapter_config.json does not match the revision", transient=True)
        return resolved(weights_sha256, weights["size"], bytes(data))

    def probe(self, submission: Submission, package: Resolved) -> None:
        """See that a package's weights can still be downloaded, without downloading them: the first PROBE_BYTES
        are read and the connection is closed. Raises FetchError as download() would. A validator uses it to tell
        an outage from the failure of one submission, on a package it fetched before."""
        received, wanted = 0, min(PROBE_BYTES, package.size)

        def take(chunk: bytes) -> None:
            nonlocal received
            received += len(chunk)
            if received >= wanted:
                raise _Enough

        try:
            self._request("GET", f"{self.endpoint}/{submission.repo}/resolve/{submission.revision}/{WEIGHTS}",
                          f"probe of {WEIGHTS}", time.monotonic() + RESOLVE_SECONDS, take)
        except _Enough:
            return
        raise FetchError(f"probe of {WEIGHTS}: {received} of {package.size} bytes", transient=True)

    def download(self, submission: Submission, package: Resolved, dest: Path) -> Path:
        """Download the package's two files into dest, checking them against what resolve() read; returns dest.
        A local failure, such as a full disk, is transient: it is not the miner's doing."""
        deadline = time.monotonic() + DOWNLOAD_SECONDS
        try:
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / WEIGHTS).open("wb") as f:
                sha256, _ = self._stream(submission, WEIGHTS, package.size, f.write, deadline)
            if sha256 != package.sha256:
                raise FetchError("the downloaded adapter_model.safetensors does not match the revision", transient=True)
            config = bytearray()
            sha256, _ = self._stream(submission, CONFIG, package.config_size, config.extend, deadline)
            if sha256 != package.config_sha256:
                raise FetchError("the downloaded adapter_config.json does not match the revision", transient=True)
            (dest / CONFIG).write_bytes(bytes(config))
        except OSError as exc:
            raise FetchError(f"local error: {str(exc)[:200]}", local=True) from None
        return dest


class LocalHub:
    """Packages in a local folder, <root>/<repo>/<revision>/, for tests and dry runs without Hugging Face."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def upload(self, adapter_dir: Path, repo: str, private: bool = True) -> str:
        if (self.root / repo).exists():
            raise ValueError(f"{repo} already exists. Use a new repo for each upload")
        h = hashlib.sha1()
        for name in sorted(ALLOWED):
            if (Path(adapter_dir) / name).is_file():
                h.update(name.encode() + (Path(adapter_dir) / name).read_bytes())
        revision = h.hexdigest()
        target = self.root / repo / revision
        target.mkdir(parents=True, exist_ok=True)
        for name in ALLOWED:
            if (Path(adapter_dir) / name).is_file():
                shutil.copyfile(Path(adapter_dir) / name, target / name)
        return revision

    def publish(self, repo: str) -> None:
        pass

    def weights_sha256(self, repo: str, revision: str) -> str:
        path = self.root / repo / revision / WEIGHTS
        if not path.is_file():
            raise ValueError(f"{repo}@{revision} cannot be checked: it holds no {WEIGHTS}")
        return sha256_file(path)

    def resolve(self, submission: Submission, hotkey: str, max_bytes: int) -> Resolved:
        folder = self.root / submission.repo / submission.revision
        if not all((folder / name).is_file() for name in REQUIRED):
            raise FetchError(f"{submission.repo}@{submission.revision} not found")
        size = (folder / WEIGHTS).stat().st_size
        if size > max_bytes:
            raise FetchError(f"{WEIGHTS} is {size} bytes; the limit is {max_bytes}")
        if (folder / CONFIG).stat().st_size > MAX_CONFIG_BYTES:
            raise FetchError(f"{CONFIG} is larger than {MAX_CONFIG_BYTES} bytes")
        weights_sha256 = sha256_file(folder / WEIGHTS)
        if not submission.matches(weights_sha256, hotkey):
            raise FetchError("adapter_model.safetensors at that revision does not match the committed hash")
        return resolved(weights_sha256, size, (folder / CONFIG).read_bytes())

    def probe(self, submission: Submission, package: Resolved) -> None:
        """See that the package can still be downloaded: here by doing so, into a folder that is thrown away."""
        with tempfile.TemporaryDirectory() as scratch:
            self.download(submission, package, Path(scratch) / "probe")

    def download(self, submission: Submission, package: Resolved, dest: Path) -> Path:
        folder = self.root / submission.repo / submission.revision
        for name in REQUIRED:
            if not (folder / name).is_file():
                raise FetchError(f"{submission.repo}@{submission.revision} not found")
        try:
            dest.mkdir(parents=True, exist_ok=True)
            for name in REQUIRED:
                shutil.copyfile(folder / name, dest / name)
        except OSError as exc:
            raise FetchError(f"local error: {str(exc)[:200]}", local=True) from None
        if (sha256_file(dest / WEIGHTS), sha256_file(dest / CONFIG)) != (package.sha256, package.config_sha256):
            raise FetchError(f"{submission.repo}@{submission.revision} changed since it was read")
        return dest
