"""Pecunia subnet: miner and validator for the invoice-understanding competition."""

__version__ = "0.2.0"

# Sent with every weight update. The subnet owner raises the chain's weights_version to this
# number when every validator must upgrade.
_major, _minor, _patch = map(int, __version__.split("."))
VERSION_KEY = _major * 10_000 + _minor * 100 + _patch
