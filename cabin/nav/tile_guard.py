"""Bounded vector tile validation before handing bytes to the native cache."""
import ctypes
import secrets
import threading
import zlib
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from http.client import HTTPException, HTTPSConnection

LIMIT = 8 << 20


def validated_tile(fetch):
    for attempt in range(2):
        try:
            data, headers = fetch(attempt)
            if not 0 < len(data) <= LIMIT:
                raise ValueError("Invalid tile length")
            if data.startswith(b"\x1f\x8b") or "gzip" in headers.get("content-encoding", "").lower():
                decoder = zlib.decompressobj(31)
                data = decoder.decompress(data, LIMIT + 1)
                if not decoder.eof or decoder.unused_data or not 0 < len(data) <= LIMIT:
                    raise ValueError("Incomplete gzip tile")
            if data.lstrip().startswith((b"<", b"{")):
                raise ValueError("Unexpected tile content")
            return data, headers.get("cache-control", "no-cache")
        except (ValueError, zlib.error, HTTPException, OSError):
            if attempt:
                raise


class TileGuard:
    def __init__(self, lib):
        self.urls = OrderedDict()
        self.lock = threading.Lock()
        guard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                with guard.lock:
                    url = guard.urls.get(self.path)
                if not url:
                    self.send_error(404)
                    return

                def fetch(attempt):
                    headers = {"Cache-Control": "no-cache"} if attempt else {}
                    parts = urlsplit(url)
                    conn = HTTPSConnection(parts.hostname, timeout=6)
                    try:
                        conn.request("GET", parts.path + ("?" + parts.query if parts.query else ""), headers=headers)
                        r = conn.getresponse()
                        if r.status != 200:
                            raise ValueError("Unexpected vector tile response")
                        data = r.read(LIMIT + 1)
                        if r.length:
                            raise ValueError("Truncated response")
                        return data, r.headers
                    finally:
                        conn.close()

                try:
                    data, policy = validated_tile(fetch)
                except (HTTPException, OSError, zlib.error, ValueError):
                    self.send_response(502)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", policy)
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("localhost", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t)
        self.callback = callback(self.route)
        lib.nova_tile_guard.argtypes = [callback]
        lib.nova_tile_guard.restype = None
        lib.nova_tile_guard(self.callback)

    def route(self, raw, out, size):
        url = raw.decode("ascii", "ignore")
        p = urlsplit(url)
        if (p.scheme != "https" or not p.netloc.endswith(".mapbox.com") or "@" in p.netloc
                or not p.path.startswith("/v4/") or not p.path.endswith(".pbf")):
            return 0
        key = "/" + secrets.token_hex(20)
        with self.lock:
            self.urls[key] = url
            if len(self.urls) > 2048:
                self.urls.popitem(last=False)
        target = f"http://localhost:{self.server.server_port}{key}".encode() + b"\0"
        if len(target) > size:
            return 0
        ctypes.memmove(out, target, len(target))
        return 1
