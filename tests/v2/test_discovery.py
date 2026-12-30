"""The ONE discovery+healthz+nonce check.

`cli.DaemonClient.alive()` and the stdio shim's `_discover()` were the same six
lines with different error handling; a stale `daemon.json` pointing at a
recycled port must be rejected by both, identically.
"""

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mainframe.service.discovery import http_client, probe, write_discovery


class FakeHTTP:
    def __init__(self, nonce=None, status=200, raises=False):
        self.nonce, self.status, self.raises = nonce, status, raises
        self.headers, self.urls = None, []

    def get(self, url, headers=None):
        self.urls.append(url)
        self.headers = headers
        if self.raises:
            raise ConnectionError("refused")
        body, status = {"ok": True, "nonce": self.nonce}, self.status

        class R:
            status_code = status

            def json(self_inner):
                return body
        return R()


@contextlib.contextmanager
def _loopback(seen: list):
    """The port of a real server that answers /healthz and records what it was sent."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            body = json.dumps({"ok": True, "nonce": "n1"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def test_the_client_never_hands_the_token_to_a_proxy(cfg, monkeypatch):
    """httpx sends loopback requests through HTTP_PROXY too: the proxy got the
    token and the daemon got nothing."""
    cfg["service"]["token"] = "synthetic"
    daemon, proxy = [], []
    with _loopback(daemon) as port, _loopback(proxy) as proxy_port:
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy_port}")
        write_discovery(cfg, port, "n1")
        with http_client(cfg, timeout=10) as http:
            assert probe(cfg, http)["port"] == port
    assert proxy == [] and daemon == ["Bearer synthetic"]


def test_probe_returns_the_info_only_for_a_matching_live_daemon(cfg):
    assert probe(cfg, http=FakeHTTP(nonce="n1")) is None          # no daemon.json at all

    write_discovery(cfg, 1234, "n1")
    assert probe(cfg, http=FakeHTTP(nonce="other")) is None       # a foreign service on a recycled port
    assert probe(cfg, http=FakeHTTP(nonce="n1", status=503)) is None
    assert probe(cfg, http=FakeHTTP(raises=True)) is None         # unreachable is not an exception

    http = FakeHTTP(nonce="n1")
    info = probe(cfg, http=http)
    assert info["port"] == 1234 and info["nonce"] == "n1" and info["pid"]
    assert http.urls == ["http://127.0.0.1:1234/healthz"] and http.headers == {}
    # the health it read comes along, so a caller asking "answering AND ready?"
    # does not pay for a second GET on every poll
    assert info["health"] == {"ok": True, "nonce": "n1"}


def test_probe_sends_the_bearer_token_when_one_is_configured(cfg):
    write_discovery(cfg, 1234, "n1")
    cfg["service"]["token"] = "s3cret"
    http = FakeHTTP(nonce="n1")
    assert probe(cfg, http=http)["port"] == 1234
    assert http.headers == {"Authorization": "Bearer s3cret"}
