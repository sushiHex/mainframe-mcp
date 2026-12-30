"""Daemon discovery: `<mainframe_dir>/daemon.json` plus THE
liveness probe every client shares.

Kept out of `daemon.py` on purpose: the CLI and the stdio shim only need to
find a running daemon, and importing `daemon.py` would drag the whole ASGI/MCP
stack into a process that just wants to POST one line of JSON-RPC.

A `daemon.json` alone proves nothing — the process may be gone and its port
recycled by an unrelated service — so `probe` also checks `/healthz` and
requires the nonce to match the file. `cli.DaemonClient.alive()` and the shim's
`_discover()` were the same six lines with different error handling.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from mainframe import __version__
from mainframe.memory.atomic import write_atomic

# Set by `mainframe serve` (the supervisor) for the `serve --once` child it runs;
# discovery records it so `mainframe down` can wait for the whole tree.
SUPERVISOR_PID_ENV = "MAINFRAME_SUPERVISOR_PID"
LOCK_HELD_EXIT = 3   # `serve --once`: another instance holds the lock


def lock_path(config) -> Path:
    return Path(config["paths"]["mainframe_dir"]) / ".daemon.lock"


def discovery_path(config) -> Path:
    return Path(config["paths"]["mainframe_dir"]) / "daemon.json"


def write_discovery(config, port: int, nonce: str):
    info = {"pid": os.getpid(), "port": port, "nonce": nonce,
            "started_at": datetime.now().isoformat(timespec="seconds"), "version": __version__}
    if os.environ.get(SUPERVISOR_PID_ENV, "").isdigit():
        info["supervisor_pid"] = int(os.environ[SUPERVISOR_PID_ENV])
    write_atomic(discovery_path(config), json.dumps(info, indent=2))


def read_discovery(config):
    p = discovery_path(config)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError):
        return None


def base_url(info: dict) -> str:
    """Where the daemon that published `info` listens: loopback, always."""
    return f"http://127.0.0.1:{info['port']}"


def auth_headers(config) -> dict:
    """What every request to the daemon carries, when a token is configured."""
    token = config["service"].get("token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def http_client(config, timeout: float = 600, **kwargs):
    """An `httpx.Client` for the daemon. It only ever speaks plain HTTP to
    loopback, so it ignores the environment's proxies, which would be sent the
    token, and trusts no certificate authority: reading the CA bundle took
    longer than the request."""
    import ssl          # neither is at the top: `mainframe hook` imports this module and never speaks HTTP

    import httpx
    return httpx.Client(timeout=timeout, headers=auth_headers(config), trust_env=False,
                        verify=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), **kwargs)


def probe(config, http) -> dict | None:
    """The discovery record of a daemon that is REALLY running, else None.

    Never raises: an unreachable port, a foreign service, a stale nonce and a
    missing file are all simply "not running" to a caller. `http` is any object
    with `.get(url, headers=...)` (the caller's pooled client, or a fake).
    The `/healthz` body it read comes along as `health`, so a caller asking
    "answering AND ready?" pays for one GET per poll, not two.
    """
    info = read_discovery(config)
    if not info:
        return None
    try:
        r = http.get(base_url(info) + "/healthz", headers=auth_headers(config))
        body = r.json()
        if r.status_code == 200 and body.get("ok") and body.get("nonce") == info.get("nonce"):
            return dict(info, health=body)
    except Exception:
        return None
    return None
