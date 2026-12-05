from __future__ import annotations
import os
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
NAME_RE = re.compile('^[0-9a-f]{32}\\.jpg$')
PATH_RE = re.compile('^/img/([0-9a-f]{32}\\.jpg)$')
DEFAULT_PORT = 8890

def public_base_url(port: int) -> str | None:
    explicit = os.environ.get('IMAGE_HOST_URL')
    if explicit:
        return explicit.rstrip('/')
    pod = os.environ.get('RUNPOD_POD_ID')
    if pod:
        return f'https://{pod}-{port}.proxy.runpod.net'
    return None

def _get(url: str, timeout: float=30) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (fcbench self-check)'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

class ImageHost:

    def __init__(self, root: Path, port: int=DEFAULT_PORT, public_base: str | None=None, bind: str='0.0.0.0'):
        self.root = Path(root)
        self.port = port
        self.bind = bind
        self.public_base = public_base if public_base is not None else public_base_url(port)
        self._server = None
        self._thread = None

    @property
    def running(self) -> bool:
        return self._server is not None

    def start(self) -> 'ImageHost':
        if self._server is not None:
            return self
        self.root.mkdir(parents=True, exist_ok=True)
        root = self.root

        class Handler(BaseHTTPRequestHandler):

            def _file(self):
                m = PATH_RE.match(self.path.split('?', 1)[0])
                return root / m.group(1) if m else None

            def _serve(self, with_body: bool):
                f = self._file()
                if f is None or not f.is_file():
                    self.send_response(404)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                data = f.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                if with_body:
                    self.wfile.write(data)

            def do_GET(self):
                self._serve(True)

            def do_HEAD(self):
                self._serve(False)

            def log_message(self, *args):
                pass
        self._server = ThreadingHTTPServer((self.bind, self.port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name='image-host', daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        self._server = None
        self._thread = None

    def local_base(self) -> str:
        return f'http://127.0.0.1:{self.port}'

    def url_for(self, name: str) -> str:
        return f'{self.public_base or self.local_base()}/img/{name}'

    def publish(self, data: bytes, name: str) -> str:
        if not NAME_RE.match(name):
            raise ValueError(f'image host names are 32 hex characters + .jpg, not {name!r}')
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f'~{secrets.token_hex(4)}.tmp'
        tmp.write_bytes(data)
        os.replace(tmp, self.root / name)
        return self.url_for(name)

    def unpublish(self, name: str) -> None:
        try:
            (self.root / name).unlink()
        except FileNotFoundError:
            pass

    def self_check(self, fetch=None) -> str:
        fetch = fetch or _get
        name = secrets.token_hex(16) + '.jpg'
        data = b'\xff\xd8\xff' + secrets.token_bytes(64) + b'\xff\xd9'
        url = self.publish(data, name)
        try:
            got = fetch(url)
        except Exception as e:
            raise RuntimeError(f'image host round trip failed via {url}: {type(e).__name__}: {e}') from e
        finally:
            self.unpublish(name)
        if got != data:
            raise RuntimeError(f'image host round trip via {url} returned different bytes')
        return url
