from __future__ import annotations
import io
import json
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from .backends import HIT_STORE_MAX_PX, RESULT_MAX_PX, encode_upload, hit_images, image_key, web_key
from .tools import Metered, _metered
RECORD_DIRNAME = 'search'

class RecordedSearch:

    def __init__(self, inner, root: Path):
        self.inner = inner
        self.root = Path(root)
        self._glock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self.counts = {'image_live': 0, 'image_served': 0, 'web_live': 0, 'web_served': 0, 'errors': 0}

    @property
    def pin(self) -> dict:
        inner = getattr(self.inner, 'pin', None) or {'backend': type(self.inner).__name__}
        return {**inner, 'record': RECORD_DIRNAME}

    @property
    def ledger(self):
        return getattr(self.inner, 'ledger', [])

    @property
    def cost_usd(self) -> float:
        return float(getattr(self.inner, 'cost_usd', 0.0) or 0.0)

    @property
    def calls(self):
        return getattr(self.inner, 'calls', [])

    @property
    def stats(self) -> dict:
        with self._glock:
            return {f'search_{k}': v for k, v in self.counts.items()}

    def close(self) -> None:
        close = getattr(self.inner, 'close', None)
        if close:
            close()

    def web(self, query: str) -> Metered:
        return self._serve('web', web_key(query), query, None, lambda: self.inner.web(query))

    def image(self, image: Image.Image | None, query: str | None) -> Metered:
        if image is None:
            return _metered(self.inner.image(image, query))
        return self._serve('image', image_key(image), query, image, lambda: self.inner.image(image, query))

    def _lock_for(self, key: str) -> threading.Lock:
        with self._glock:
            return self._locks.setdefault(key, threading.Lock())

    def _bump(self, name: str) -> None:
        with self._glock:
            self.counts[name] += 1

    def _dir(self, kind: str, key: str) -> Path:
        return self.root / kind / key[:24]

    def _serve(self, kind: str, key: str, query, image, call) -> Metered:
        with self._lock_for(key):
            rec = self._load(kind, key)
            if rec is not None:
                self._bump(f'{kind}_served')
                return rec
            m = _metered(call())
            if m.error:
                self._bump('errors')
                return m
            self._write(kind, key, query, image, m)
            self._bump(f'{kind}_live')
            return m

    def _load(self, kind: str, key: str) -> Metered | None:
        d = self._dir(kind, key)
        p = d / 'result.json'
        if not p.exists():
            return None
        rec = json.loads(p.read_text(encoding='utf-8'))
        if rec.get('key') != key:
            return None
        hits = []
        for h in rec.get('hits') or []:
            h = dict(h)
            f = h.pop('image_file', None)
            if f:
                full, preview, _ = hit_images((d / f).read_bytes(), getattr(self.inner, 'store_max_px', HIT_STORE_MAX_PX), getattr(self.inner, 'result_max_px', RESULT_MAX_PX))
                h['image'], h['preview'] = (full, preview)
            hits.append(h)
        return Metered(hits, 0.0, raw=rec.get('raw'), attempts=int(rec.get('attempts') or 1))

    def _write(self, kind: str, key: str, query, image, m: Metered) -> None:
        final = self._dir(kind, key)
        if final.exists():
            return
        tmp = final.parent / f'~{secrets.token_hex(4)}'
        tmp.mkdir(parents=True, exist_ok=True)
        hits_out = []
        for i, h in enumerate(list(m.value or []), 1):
            out = {k: v for k, v in h.items() if k not in ('image', 'preview', 'image_bytes')}
            im = h.get('image')
            if im is not None:
                data = h.get('image_bytes')
                ext = {'JPEG': 'jpg', 'MPO': 'jpg', 'PNG': 'png', 'WEBP': 'webp', 'GIF': 'gif'}.get(h.get('image_format') or '', 'png')
                if data is None:
                    buf = io.BytesIO()
                    im.save(buf, format='PNG')
                    data, ext = (buf.getvalue(), 'png')
                name = f'hit_{i:02d}.{ext}'
                (tmp / name).write_bytes(data)
                out['image_file'] = name
                out['image_size'] = list(im.size)
            hits_out.append(out)
        if image is not None:
            max_px = getattr(self.inner, 'upload_max_px', None)
            data = encode_upload(image, max_px) if max_px else encode_upload(image)
            (tmp / 'query.jpg').write_bytes(data)
        rec = {'kind': kind, 'key': key, 'query': query, 'utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'cost': m.cost, 'attempts': getattr(m, 'attempts', 1), 'hits': hits_out, 'raw': getattr(m, 'raw', None)}
        (tmp / 'result.json').write_text(json.dumps(rec, indent=1, default=str), encoding='utf-8')
        try:
            os.replace(tmp, final)
        except OSError:
            if not final.exists():
                raise

def build_serper_lens(run_dir: Path, cfg: dict, live: bool=True):
    from . import backends, imagehost
    port = int(cfg.get('image_host_port') or imagehost.DEFAULT_PORT)
    host = imagehost.ImageHost(Path(run_dir) / RECORD_DIRNAME / 'outbox', port=port)
    if live:
        if not os.environ.get('SERPER_API_KEY'):
            raise SystemExit('search=serper_lens needs SERPER_API_KEY in the environment')
        if host.public_base is None:
            raise SystemExit(f'search=serper_lens needs a public URL for the image host: set IMAGE_HOST_URL, or run on RunPod (RUNPOD_POD_ID) with port {port} exposed as an HTTP port')
        host.start()
        host.self_check()
    inner = backends.SerperLensSearch(image_host=host, web_backend=backends.OpenRouterPluginSearch(top_k=int(cfg.get('web_top_k', backends.MAX_SEARCH_HITS)), enabled=live), usd_per_credit=float(cfg.get('serper_usd_per_credit', backends.SERPER_USD_PER_CREDIT)), result_max_px=int(cfg.get('search_image_max_px', backends.RESULT_MAX_PX)), upload_max_px=int(cfg.get('search_upload_max_px', backends.UPLOAD_MAX_PX)))
    return RecordedSearch(inner, Path(run_dir) / RECORD_DIRNAME)
