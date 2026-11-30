"""A miner's on-chain commitment: which adapter to evaluate, pinned to one Hugging Face commit.

Format (commit-v1): "<hf_repo_id>@<revision>:<sha>", stored as one Raw field of at most 128 bytes.
revision is the 40-hex Hugging Face commit of the upload. sha is the first 32 hex digits of
sha256(<sha256 of adapter_model.safetensors> + <committing hotkey's ss58 address>).

Binding the hash to the hotkey stops replays: commitments are visible before they land, but a
copier who sends someone else's string, even ahead of it, fails verification for their own hotkey.
They cannot compute the right hash until the weights are public, and by then they are later.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

MAX_BYTES = 128  # one Raw field of the chain's commitments pallet
SHA_CHARS = 32
# Hugging Face's repo id rules, slightly stricter: each part starts and ends with a letter or digit.
REPO_PART = r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?"
PATTERN = re.compile(rf"(?P<repo>{REPO_PART}/{REPO_PART})@(?P<revision>[0-9a-f]{{40}}):(?P<sha>[0-9a-f]{{{SHA_CHARS}}})")


def valid_repo(repo: str) -> bool:
    """True for "<namespace>/<name>" ids that Hugging Face accepts: no "--" or "..", no ".git" ending."""
    return (re.fullmatch(f"{REPO_PART}/{REPO_PART}", repo) is not None
            and "--" not in repo and ".." not in repo and not repo.endswith(".git"))


def secure_hash(adapter_sha256: str, hotkey: str) -> str:
    return hashlib.sha256((adapter_sha256.lower() + hotkey).encode()).hexdigest()[:SHA_CHARS]


@dataclass(frozen=True)
class Submission:
    repo: str
    revision: str
    sha: str  # secure_hash(adapter weights sha256, committing hotkey)

    @classmethod
    def of(cls, repo: str, revision: str, adapter_sha256: str, hotkey: str) -> Submission:
        return cls(repo, revision.lower(), secure_hash(adapter_sha256, hotkey))

    def encode(self) -> str:
        text = f"{self.repo}@{self.revision}:{self.sha}"
        if not PATTERN.fullmatch(text) or not valid_repo(self.repo):
            raise ValueError(f"not a valid commitment: {text!r}; check the Hugging Face repo name")
        if len(text.encode()) > MAX_BYTES:
            raise ValueError(f"the commitment is {len(text.encode())} bytes and the chain allows {MAX_BYTES}: "
                             "use a shorter Hugging Face repo name")
        return text

    @classmethod
    def parse(cls, text) -> Submission | None:
        """The submission in a commitment string, or None if it is not a valid one."""
        if not isinstance(text, str) or len(text.encode()) > MAX_BYTES:
            return None
        match = PATTERN.fullmatch(text.strip())
        if not match or not valid_repo(match["repo"]):
            return None
        return cls(match["repo"], match["revision"], match["sha"])

    def matches(self, adapter_sha256: str, hotkey: str) -> bool:
        """True if these weights, committed by this hotkey, are what the commitment names."""
        return secure_hash(adapter_sha256, hotkey) == self.sha
