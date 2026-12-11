"""Pecunia signer: hold the validator's hotkey; set weights and sign heartbeats over a socket.

Run it as its own user, the only one that can read the wallet, and the validator as another user that can reach
the socket (pecunia/signer.py says what may be asked; docs/validator-guide.md, Security, shows a setup):

  python neurons/signer.py --socket /run/pecunia/signer.sock --wallet.name validator --wallet.hotkey default
  python neurons/validator.py --signer /run/pecunia/signer.sock ...

The validator then never opens a wallet file. The contract names the network and subnet, as for the validator:
--netuid or --network on its own may only repeat the contract's, and another subnet needs both. --fake-chain
serves a chain kept in a JSON file, for trials.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runs from a checkout without installing

from pecunia import chain as chains, contract as contracts, signer  # noqa: E402

log = logging.getLogger("pecunia.signer")


class FreshFakeChain:
    """A fake chain read from its file anew for every request: the validator and the test or trial driving the
    chain write the same file, and a copy loaded once would overwrite their changes with old ones."""

    def __init__(self, path: Path, hotkey: str):
        self.path, self.hotkey = Path(path), hotkey

    def __getattr__(self, name):
        return getattr(chains.FakeChain(self.path, hotkey=self.hotkey), name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True, help="path of the Unix socket to serve, in a folder only the "
                                                        "signer and the validator's group can enter")
    parser.add_argument("--contract", default=str(contracts.DEFAULT_PATH))
    parser.add_argument("--netuid", type=int, help="subnet id (default: the contract's)")
    parser.add_argument("--network", help="finney, test or local (default: the contract's)")
    parser.add_argument("--chain-endpoint", help="ws:// or wss:// address of a node of that network")
    parser.add_argument("--wallet.name", dest="wallet_name", default="default")
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    parser.add_argument("--wallet.path", dest="wallet_path", default="~/.bittensor/wallets")
    parser.add_argument("--fake-chain", help="JSON file standing in for the chain")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.umask(0o077)

    try:
        contract = contracts.load(args.contract)
    except (OSError, ValueError) as exc:
        parser.error(f"the contract cannot be used: {exc}")
    if args.fake_chain:
        chain = FreshFakeChain(Path(args.fake_chain), args.wallet_hotkey)
    else:
        try:
            network, netuid = contracts.subnet(contract, args.netuid, args.network)
        except ValueError as exc:
            parser.error(str(exc))
        chain = chains.BittensorChain(network, netuid, args.wallet_name, args.wallet_hotkey, args.wallet_path,
                                      args.chain_endpoint)
    server = signer.Server(Path(args.socket), chain)
    log.info("signing for %s on %s", chain.hotkey, args.socket)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        Path(args.socket).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
