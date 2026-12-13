"""Phase 8: start the chat UI with Streamlit's IP lookups answered locally.

Streamlit 1.67 looks up two addresses and caches each one only when it is not ``None``
(``streamlit/net_util.py``):

* the internal IP, with a UDP ``connect`` to a public resolver address;
* the external IP, with HTTP and then HTTPS requests to an IP echo service.

It does so at start-up when ``server.address`` is a wildcard and ``browser.serverAddress`` is
unset, and for every websocket whose ``Origin`` it does not recognise
(``server_util.is_url_from_allowed_origins``). A failed lookup is not cached, so any page that
opens a websocket with a foreign ``Origin`` makes the UI try again (docs/decisions.md, 20.18).

This launcher sets both caches to ``127.0.0.1`` in its own process and then hands over to
Streamlit's CLI, as ``streamlit run ui/app.py [options]``. ``127.0.0.1`` is already an allowed
origin, so the pre-set value allows nothing new. ``.streamlit/config.toml`` and the
``STREAMLIT_*`` variables apply exactly as under ``streamlit run``. If a Streamlit upgrade
removes either cache, the launcher refuses to start rather than let the lookups through.

Usage (``make ui`` and the ``ui`` image): ``python ui/launcher.py [streamlit run options]``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

LOOPBACK: Final = "127.0.0.1"
CACHE_ATTRIBUTES: Final = ("_internal_ip", "_external_ip")
APP: Final = Path(__file__).resolve().with_name("app.py")
EXIT_UNSUPPORTED: Final = 10
UNSUPPORTED_MESSAGE: Final = (
    "error: streamlit.net_util has no _internal_ip/_external_ip cache in this Streamlit "
    "version, so the UI could look up its public IP on the internet; refusing to start. "
    "Install the locked version (uv.lock).\n"
)


class UnsupportedStreamlitError(RuntimeError):
    """Streamlit no longer has the IP caches this launcher sets."""


def preseed_ip_caches() -> None:
    """Answer Streamlit's internal and external IP lookups with ``127.0.0.1``, in this process."""
    from streamlit import net_util

    missing = [name for name in CACHE_ATTRIBUTES if not hasattr(net_util, name)]
    if missing:
        raise UnsupportedStreamlitError(", ".join(missing))
    for name in CACHE_ATTRIBUTES:
        setattr(net_util, name, LOOPBACK)


def _streamlit_cli() -> Callable[..., object]:
    from streamlit.web import cli

    command: Callable[..., object] = cli.main
    return command


def main(argv: Sequence[str] | None = None) -> int:
    """Set the caches, then run ``streamlit run ui/app.py`` with the given options."""
    options = list(sys.argv[1:] if argv is None else argv)
    try:
        preseed_ip_caches()
    except UnsupportedStreamlitError:
        sys.stderr.write(UNSUPPORTED_MESSAGE)
        return EXIT_UNSUPPORTED
    _streamlit_cli()(args=["run", str(APP), *options], prog_name="streamlit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
