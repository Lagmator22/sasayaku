"""What a visitor of a shared (public) host may reach.

With PUBLIC_SANDBOX=1 the agent's tools and the browser terminal belong to a
stranger. They may read the files that visitor uploaded, and nothing else on
this machine, and open public web addresses only. Without it (your own machine)
nothing here restricts anything.
"""
from __future__ import annotations

import ipaddress
import os
import socket
from pathlib import Path
from urllib.parse import urlparse

NOT_YOURS = ("Error: on this shared demo only files you uploaded can be opened. "
             "Ask the user to attach the file.")


def is_public() -> bool:
    return os.environ.get("PUBLIC_SANDBOX", "0").strip().lower() in ("1", "true", "yes")


def _roots() -> list[Path]:
    roots = [os.environ.get("VOICE_BOOKS_DIR"), os.environ.get("SASAYAKU_UPLOADS_DIR")]
    return [Path(r).resolve() for r in roots if r]


def may_read(path: Path | str) -> bool:
    """Whether a tool may open this file. Links are followed first, so one that
    points out of the workspace is refused."""
    if not is_public():
        return True
    try:
        real = Path(path).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return any(real.is_relative_to(root) for root in _roots())


def why_not_url(url: str) -> str | None:
    """Why this address may not be opened, or None if it may.

    A host name is looked up, because a public name can point at this machine
    or its network."""
    if not is_public():
        return None
    try:
        parsed = urlparse((url or "").strip())
        host = (parsed.hostname or "").rstrip(".").lower()
    except ValueError:
        return "Error: that is not a valid web address."
    if parsed.scheme not in ("http", "https"):
        return "Error: only http and https addresses can be opened here."
    if not host or host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return "Error: addresses on this machine or its network cannot be opened."
    try:
        found = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except (OSError, UnicodeError):
        return f"Error: {host} could not be found."
    for address in found:
        if not ipaddress.ip_address(address.split("%")[0]).is_global:
            return "Error: addresses on this machine or its network cannot be opened."
    return None
