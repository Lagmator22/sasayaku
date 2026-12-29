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
import socketserver
import threading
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


# -- A way out that only leads to the public internet ------------------------
#
# Looking at an address before it is opened is not enough: a page can redirect,
# and a name can point somewhere else a moment later. So on a shared host the
# browser and the page reader go through this proxy. It looks a name up once
# and connects to the very address it has checked.

def _connect(host: str, port: int) -> socket.socket:
    last: Exception = OSError("no address")
    for *_, where in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(where[0].split("%")[0]).is_global:
            raise PermissionError(host)
        try:
            return socket.create_connection(where[:2], timeout=20)
        except OSError as exc:
            last = exc
    raise last


class _Way(socketserver.StreamRequestHandler):
    timeout = 60

    def handle(self) -> None:
        try:
            method, target, version = self.rfile.readline(65536).decode("latin-1").split()
            head = []
            while (line := self.rfile.readline(65536)) not in (b"\r\n", b"\n", b""):
                head.append(line)
        except (ValueError, OSError):
            return
        tunnel = method == "CONNECT"
        try:
            parsed = urlparse(f"//{target}" if tunnel else target)
            port = parsed.port or (443 if tunnel else 80)
            if port not in (80, 443, 8080, 8443):
                raise PermissionError(str(port))
            out = _connect(parsed.hostname or "", port)
        except PermissionError:
            return self._say("403 Forbidden")
        except (OSError, ValueError):
            return self._say("502 Bad Gateway")
        with out:
            if tunnel:
                self._say("200 Connection established")
            else:
                path = parsed._replace(scheme="", netloc="").geturl() or "/"
                keep = [h for h in head if not h.lower().startswith((b"proxy-", b"connection:"))]
                out.sendall(f"{method} {path} HTTP/1.1\r\n".encode("latin-1")
                            + b"".join(keep) + b"Connection: close\r\n\r\n")
            back = threading.Thread(target=self._pass, args=(out.recv, self.connection), daemon=True)
            back.start()
            self._pass(self.rfile.read1, out)
            back.join()

    def _say(self, status: str) -> None:
        try:
            self.connection.sendall(f"HTTP/1.1 {status}\r\nContent-Length: 0\r\n\r\n".encode()
                                    if not status.startswith("200")
                                    else f"HTTP/1.1 {status}\r\n\r\n".encode())
        except OSError:
            pass

    @staticmethod
    def _pass(read, to: socket.socket) -> None:
        try:
            while data := read(65536):
                to.sendall(data)
        except OSError:
            pass
        try:
            to.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class _Ways(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


_way: str | None = None
_way_lock = threading.Lock()


def way_out() -> str | None:
    """The proxy to use on a shared host, started when first needed. None on
    your own machine."""
    global _way
    if not is_public():
        return None
    with _way_lock:
        if _way is None:
            server = _Ways(("127.0.0.1", 0), _Way)
            threading.Thread(target=server.serve_forever, daemon=True, name="way-out").start()
            _way = f"http://127.0.0.1:{server.server_address[1]}"
        return _way
