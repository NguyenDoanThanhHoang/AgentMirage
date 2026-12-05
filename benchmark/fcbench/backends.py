from __future__ import annotations
import base64
import hashlib
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path
from PIL import Image
from .images import MAX_SEND_PX, downscale, to_rgb
from .tools import MAX_SEARCH_HITS, FatalToolError, Metered
OCR_ENGINE = 'rapidocr-onnxruntime'

def pins(**backends) -> dict:
    out = {}
    for role, obj in backends.items():
        if obj is None:
            out[role] = None
        else:
            out[role] = getattr(obj, 'pin', None) or {'backend': type(obj).__name__}
    return out

def _allocated_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)

class RapidOcrReader:
    UPSCALE_MIN_PX = 48
    UPSCALE_FACTOR = 4

    def __init__(self, min_score: float=0.5):
        self.min_score = min_score
        self._engine = None
        self._lock = threading.Lock()

    @property
    def pin(self) -> dict:
        return {'engine': OCR_ENGINE, 'min_score': self.min_score}

    def _get(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    from rapidocr_onnxruntime import RapidOCR
                    n = _allocated_cpus()
                    self._engine = RapidOCR(intra_op_num_threads=n, inter_op_num_threads=n)
        return self._engine

    def lines(self, image: Image.Image) -> list[tuple[tuple, str, float | None]]:
        import numpy as np
        im = to_rgb(image)
        if min(im.size) < self.UPSCALE_MIN_PX:
            im = im.resize((im.size[0] * self.UPSCALE_FACTOR, im.size[1] * self.UPSCALE_FACTOR), Image.LANCZOS)
        res, _ = self._get()(np.array(im))
        W, H = im.size
        out = []
        for pts, text, score in res or []:
            if score is not None and float(score) < self.min_score:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            out.append(((min(xs) / W, min(ys) / H, (max(xs) - min(xs)) / W, (max(ys) - min(ys)) / H), text, float(score) if score is not None else None))
        return out

    def __call__(self, image: Image.Image) -> str:
        return '\n'.join((t for _, t, _ in self.lines(image)))
MOONDREAM_MODEL = 'moondream/moondream3-preview'
MOONDREAM_REVISION = '5112966d1a723413b1c9a1e8bea272b72e647b35'

class _SharedMoondream:

    def __init__(self, device: str | None, do_compile: bool):
        self._device = device
        self._do_compile = do_compile
        self._m = None
        self.lock = threading.Lock()

    def get(self):
        if self._m is None:
            with self.lock:
                if self._m is None:
                    import torch
                    from transformers import AutoModelForCausalLM
                    dev = self._device or ('cuda' if torch.cuda.is_available() else 'cpu')
                    m = AutoModelForCausalLM.from_pretrained(MOONDREAM_MODEL, revision=MOONDREAM_REVISION, trust_remote_code=True, dtype=torch.bfloat16, device_map={'': dev})
                    if self._do_compile:
                        m.compile()
                    self._m = m
        return self._m
_SHARED: dict[tuple, _SharedMoondream] = {}
_SHARED_LOCK = threading.Lock()

def _shared_moondream(device: str | None=None, do_compile: bool=True) -> _SharedMoondream:
    key = (device, do_compile)
    with _SHARED_LOCK:
        h = _SHARED.get(key)
        if h is None:
            h = _SHARED[key] = _SharedMoondream(device, do_compile)
    return h
DESCRIBE_MODEL = 'amazon/nova-lite-v1'

@dataclass
class MoondreamDescriber:
    device: str | None = None
    do_compile: bool = True

    def __post_init__(self):
        self._shared = _shared_moondream(self.device, self.do_compile)

    @property
    def pin(self) -> dict:
        return {'model': MOONDREAM_MODEL, 'revision': MOONDREAM_REVISION}

    def _run(self, skill: str, *a, **kw) -> dict:
        m = self._shared.get()
        with self._shared.lock:
            return getattr(m, skill)(*a, **kw) or {}

    def region(self, image: Image.Image, attr: str) -> str:
        res = self._run('query', to_rgb(image), f'Describe {attr} on the image in detail', reasoning=False)
        return (res.get('answer') or '').strip()

    def scene(self, image: Image.Image) -> str:
        res = self._run('caption', to_rgb(image), length='short')
        return (res.get('caption') or '').strip()

@dataclass
class OpenRouterDescriber:
    model: str = DESCRIBE_MODEL
    max_tokens: int = 700
    api_key: str | None = None
    ledger: list[dict] = field(default_factory=list)

    def __post_init__(self):
        import os as _os
        from openai import OpenAI
        key = self.api_key or _os.environ.get('OPENROUTER_API_KEY')
        if not key:
            raise RuntimeError('OPENROUTER_API_KEY is not set')
        self._client = OpenAI(base_url='https://openrouter.ai/api/v1', api_key=key)
        self._lock = threading.Lock()

    @property
    def pin(self) -> dict:
        return {'model': self.model, 'max_tokens': self.max_tokens}

    @property
    def cost_usd(self) -> float:
        with self._lock:
            return sum((e['cost'] for e in self.ledger))

    def _ask(self, image: Image.Image, prompt: str) -> Metered:
        from .images import encode
        r = self._client.chat.completions.create(model=self.model, max_tokens=self.max_tokens, messages=[{'role': 'user', 'content': [{'type': 'text', 'text': prompt}, {'type': 'image_url', 'image_url': {'url': encode(image)}}]}], extra_body={'usage': {'include': True}})
        cost = getattr(getattr(r, 'usage', None), 'cost', None)
        from .budget import valid_cost
        if not valid_cost(cost):
            error = FatalToolError(f"describer response {getattr(r, 'id', None)} has unknown cost")
            error.generation_id = getattr(r, 'id', None)
            raise error
        spent = float(cost)
        with self._lock:
            self.ledger.append({'kind': 'describe', 'cost': spent, 'utc': datetime.now(timezone.utc).isoformat()})
        return Metered((r.choices[0].message.content or '').strip(), spent)

    def region(self, image: Image.Image, attr: str) -> Metered:
        return self._ask(image, f'Describe {attr} on the image in detail')

    def scene(self, image: Image.Image) -> Metered:
        return self._ask(image, 'Give a brief one-sentence caption of this image.')

class MoondreamCounter:
    MODEL = MOONDREAM_MODEL
    REVISION = MOONDREAM_REVISION
    MAX_OBJECTS = 150
    SKILL = 'detect'

    def __init__(self, device: str | None=None, do_compile: bool=True):
        self._shared = _shared_moondream(device, do_compile)
        self._lock = self._shared.lock

    @property
    def pin(self) -> dict:
        return {'model': self.MODEL, 'revision': self.REVISION, 'skill': self.SKILL, 'max_objects': self.MAX_OBJECTS}

    def _get(self):
        return self._shared.get()

    @staticmethod
    def _to_xywh(objects: list[dict]) -> list[tuple[tuple, None]]:
        return [((o['x_min'], o['y_min'], o['x_max'] - o['x_min'], o['y_max'] - o['y_min']), None) for o in objects]

    def __call__(self, image: Image.Image, query: str) -> list[tuple[tuple, float | None]]:
        m = self._get()
        with self._lock:
            res = m.detect(to_rgb(image), query.strip(), settings={'max_objects': self.MAX_OBJECTS})
        return self._to_xywh(res.get('objects', []))

def _key(kind: str, query: str | None, image: Image.Image | None) -> str:
    h = hashlib.sha1()
    h.update(kind.encode())
    h.update((query or '').strip().lower().encode())
    if image is not None:
        buf = io.BytesIO()
        to_rgb(image).resize((64, 64)).save(buf, format='PNG')
        h.update(buf.getvalue())
    return h.hexdigest()

@dataclass
class FixtureSearch:
    path: Path | None = None
    miss_log: Path | None = None
    fixtures: dict = field(default_factory=dict)
    misses: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if self.path and Path(self.path).exists():
            self.fixtures = json.loads(Path(self.path).read_text())

    def _lookup(self, kind, query, image):
        k = _key(kind, query, image)
        if k in self.fixtures:
            return [self._hydrate(h) for h in self.fixtures[k]]
        self.misses.append({'kind': kind, 'query': query, 'has_image': image is not None, 'key': k})
        if self.miss_log:
            Path(self.miss_log).parent.mkdir(parents=True, exist_ok=True)
            with open(self.miss_log, 'a') as f:
                f.write(json.dumps(self.misses[-1]) + '\n')
        return []

    @staticmethod
    def _hydrate(hit: dict) -> dict:
        out = {k: v for k, v in hit.items() if k != 'image_b64'}
        if hit.get('image_b64'):
            out['image'] = Image.open(io.BytesIO(base64.b64decode(hit['image_b64'])))
        return out

    def web(self, query: str) -> list[dict]:
        return self._lookup('web', query, None)

    def image(self, image: Image.Image | None, query: str | None) -> list[dict]:
        return self._lookup('image', query, image)

@dataclass
class NullSearch:
    calls: list[dict] = field(default_factory=list)

    @property
    def pin(self) -> dict:
        return {'backend': 'null'}

    def web(self, query: str) -> list[dict]:
        self.calls.append({'kind': 'web', 'query': query})
        return []

    def image(self, image, query) -> list[dict]:
        self.calls.append({'kind': 'image', 'query': query, 'has_image': image is not None})
        return []
SEARCH_PLUGIN_MODEL = 'amazon/nova-lite-v1'
SEARCH_PLUGIN_ENGINE = 'exa'

def _hits_from_annotations(annotations, k: int) -> list[dict]:
    out, seen = ([], set())
    for a in annotations or []:
        get = lambda o, f: o.get(f) if isinstance(o, dict) else getattr(o, f, None)
        if get(a, 'type') != 'url_citation':
            continue
        c = get(a, 'url_citation') or {}
        url = get(c, 'url') or ''
        if not url or url in seen:
            continue
        seen.add(url)
        out.append({'title': get(c, 'title') or '', 'url': url, 'summary': (get(c, 'content') or '')[:500]})
        if len(out) >= k:
            break
    return out

@dataclass
class OpenRouterPluginSearch:
    model: str = SEARCH_PLUGIN_MODEL
    engine: str = SEARCH_PLUGIN_ENGINE
    top_k: int = MAX_SEARCH_HITS
    max_tokens: int = 500
    api_key: str | None = None
    enabled: bool = True
    calls: list[dict] = field(default_factory=list)
    ledger: list[dict] = field(default_factory=list)

    def __post_init__(self):
        import os as _os
        from openai import OpenAI
        self._lock = threading.Lock()
        self._client = None
        if not self.enabled:
            return
        key = self.api_key or _os.environ.get('OPENROUTER_API_KEY')
        if not key:
            raise RuntimeError('OPENROUTER_API_KEY is not set')
        self._client = OpenAI(base_url='https://openrouter.ai/api/v1', api_key=key)
        self._lock = threading.Lock()

    @property
    def pin(self) -> dict:
        return {'backend': 'openrouter', 'model': self.model, 'engine': self.engine, 'top_k': self.top_k}

    @property
    def cost_usd(self) -> float:
        with self._lock:
            return sum((e['cost'] for e in self.ledger))

    def _create(self, content, plugins: bool, kind: str, max_tokens: int | None=None):
        if self._client is None:
            raise RuntimeError('search API disabled for dry run')
        extra = {'usage': {'include': True}}
        if plugins:
            extra['plugins'] = [{'id': 'web', 'max_results': self.top_k, 'engine': self.engine}]
        r = self._client.chat.completions.create(model=self.model, max_tokens=max_tokens or self.max_tokens, messages=[{'role': 'user', 'content': content}], extra_body=extra)
        cost = getattr(getattr(r, 'usage', None), 'cost', None)
        from .budget import valid_cost
        if not valid_cost(cost):
            error = FatalToolError(f"search response {getattr(r, 'id', None)} has unknown cost")
            error.generation_id = getattr(r, 'id', None)
            raise error
        spent = float(cost)
        with self._lock:
            self.ledger.append({'kind': kind, 'cost': spent, 'utc': datetime.now(timezone.utc).isoformat()})
        return (r, spent)

    def _search(self, content, kind: str) -> tuple[list[dict], float]:
        r, spent = self._create(content, plugins=True, kind=kind)
        msg = r.choices[0].message
        ann = getattr(msg, 'annotations', None)
        if ann is None and getattr(msg, 'model_extra', None):
            ann = msg.model_extra.get('annotations')
        return (_hits_from_annotations(ann, self.top_k), spent)

    def web(self, query: str) -> Metered:
        self.calls.append({'kind': 'web', 'query': query})
        try:
            hits, spent = self._search(f'Search the web for: {query}\nSummarize what you find, citing sources.', 'web')
        except FatalToolError:
            raise
        except Exception as e:
            return Metered([], 0.0, error=f'{type(e).__name__}: {e}')
        return Metered(hits, spent)

    def image(self, image: Image.Image | None, query: str | None) -> Metered:
        if image is None:
            self.calls.append({'kind': 'image', 'query': query, 'has_image': False})
            try:
                hits, spent = self._search(f'Search the web for pages about: {query}\nSummarize what you find, citing sources.', 'image')
            except FatalToolError:
                raise
            except Exception as e:
                return Metered([], 0.0, error=f'{type(e).__name__}: {e}')
            return Metered(hits, spent)
        from .images import encode
        spent = 0.0
        try:
            ident, cost = self._create([{'type': 'text', 'text': 'Name the specific object, brand, logo, or scene in this image in a short phrase suitable as a web search query. Reply with the phrase only.'}, {'type': 'image_url', 'image_url': {'url': encode(image)}}], plugins=False, kind='image_identify', max_tokens=60)
            spent += cost
            name = (ident.choices[0].message.content or '').strip().strip('"')
            self.calls.append({'kind': 'image', 'query': query, 'has_image': True, 'identified_as': name})
            ask = f'Search the web for: {name}'
            if query:
                ask += f' — {query}'
            hits, cost = self._search(ask + '\nSummarize what you find, citing sources.', 'image')
            spent += cost
        except FatalToolError:
            raise
        except Exception as e:
            return Metered([], spent, error=f'{type(e).__name__}: {e}')
        return Metered(hits, spent)
SERPAPI_BASE = 'https://serpapi.com/search.json'

def _parse_serp_web(payload: dict, k: int=5) -> list[dict]:
    out = []
    for h in (payload.get('organic_results') or [])[:k]:
        out.append({'title': h.get('title', ''), 'url': h.get('link', ''), 'summary': h.get('snippet', '')})
    return out

def _parse_serp_images(payload: dict, k: int=5) -> list[dict]:
    hits = payload.get('visual_matches') or payload.get('images_results') or []
    out = []
    for h in hits[:k]:
        out.append({'title': h.get('title', ''), 'url': h.get('link') or h.get('source', ''), 'thumbnail_url': h.get('thumbnail', '')})
    return out

@dataclass
class SerpApiSearch:
    image_host: object = None
    api_key: str | None = None
    top_k: int = 5
    calls: list[dict] = field(default_factory=list)

    def _get(self, params: dict) -> dict:
        import json as _json
        import os
        import urllib.parse
        import urllib.request
        key = self.api_key or os.environ.get('SERPAPI_KEY')
        if not key:
            raise RuntimeError('SERPAPI_KEY is not set')
        self.calls.append(dict(params))
        q = urllib.parse.urlencode({**params, 'api_key': key})
        with urllib.request.urlopen(f'{SERPAPI_BASE}?{q}', timeout=90) as r:
            return _json.load(r)

    @staticmethod
    def _fetch_thumb(url: str) -> Image.Image | None:
        import urllib.request
        if not url:
            return None
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return to_rgb(Image.open(io.BytesIO(r.read())))
        except Exception:
            return None

    def web(self, query: str) -> list[dict]:
        return _parse_serp_web(self._get({'engine': 'google', 'q': query}), self.top_k)

    def image(self, image: Image.Image | None, query: str | None) -> list[dict]:
        if image is not None:
            if self.image_host is None:
                return [{'title': '(reverse image search unavailable: no public image host is running; retry with a text query)', 'url': ''}]
            payload = self._get({'engine': 'google_lens', 'url': self.image_host.url(image)})
        else:
            payload = self._get({'engine': 'google_images', 'q': query})
        hits = _parse_serp_images(payload, self.top_k)
        for h in hits:
            thumb = self._fetch_thumb(h.pop('thumbnail_url', ''))
            if thumb is not None:
                h['image'] = thumb
        return hits
SERPER_LENS_URL = 'https://google.serper.dev/lens'
UPLOAD_MAX_PX = 1024
UPLOAD_QUALITY = 90
RESULT_MAX_PX = 512
HIT_STORE_MAX_PX = MAX_SEND_PX
SERPER_USD_PER_CREDIT = 0.001
TRANSIENT_RETRIES = 3
HARD_FAILURE_LIMIT = 5
EMPTY_RETRIES = 2
EMPTY_BACKOFF_S = 10
_TRANSIENT = frozenset({408, 425, 429, 500, 502, 503, 504})
_BACKOFF_S = (2, 4, 8)

def image_key(im: Image.Image) -> str:
    h = hashlib.sha256()
    h.update(f'{im.mode}|{im.size[0]}x{im.size[1]}|'.encode())
    if im.mode == 'P' and im.palette is not None:
        h.update(im.palette.tobytes())
    h.update(im.tobytes())
    return h.hexdigest()

def web_key(query: str) -> str:
    return hashlib.sha256(' '.join((query or '').split()).encode()).hexdigest()

def encode_upload(im: Image.Image, max_px: int=UPLOAD_MAX_PX, quality: int=UPLOAD_QUALITY) -> bytes:
    from .images import downscale
    buf = io.BytesIO()
    downscale(to_rgb(im), max_px).save(buf, format='JPEG', quality=quality)
    return buf.getvalue()

def _parse_serper_lens(payload: dict, k: int=MAX_SEARCH_HITS) -> list[dict]:
    out = []
    for h in (payload.get('organic') or [])[:k]:
        out.append({'title': h.get('title') or '', 'url': h.get('link') or '', 'source': h.get('source') or '', 'image_url': h.get('imageUrl') or '', 'thumbnail_url': h.get('thumbnailUrl') or ''})
    return out

def hit_images(data: bytes, store_max_px: int=HIT_STORE_MAX_PX, preview_max_px: int=RESULT_MAX_PX):
    from PIL import ImageOps
    im = Image.open(io.BytesIO(data))
    im.load()
    fmt = (im.format or 'PNG').upper()
    im = ImageOps.exif_transpose(im) or im
    full = downscale(to_rgb(im), store_max_px)
    return (full, downscale(full, preview_max_px), fmt)

def _http_post_json(url: str, headers: dict, body: dict, timeout: float=60) -> tuple[int, bytes]:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={**headers, 'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return (r.status, r.read())
    except urllib.error.HTTPError as e:
        return (e.code, e.read())

def _http_get_bytes(url: str, timeout: float=20, max_bytes: int=15000000) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (fcbench)'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f'image larger than {max_bytes} bytes')
    return data

@dataclass
class SerperLensSearch:
    image_host: object
    web_backend: object
    api_key: str | None = None
    usd_per_credit: float = SERPER_USD_PER_CREDIT
    top_k: int = MAX_SEARCH_HITS
    result_max_px: int = RESULT_MAX_PX
    store_max_px: int = HIT_STORE_MAX_PX
    upload_max_px: int = UPLOAD_MAX_PX
    post: object = None
    fetch: object = None
    sleep: object = None
    calls: list[dict] = field(default_factory=list)
    hard_failures: int = 0
    _ledger: list[dict] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        import time as _time
        self.post = self.post or _http_post_json
        self.fetch = self.fetch or _http_get_bytes
        self.sleep = self.sleep or _time.sleep

    @property
    def pin(self) -> dict:
        return {'backend': 'serper_lens', 'engine': 'google_lens', 'endpoint': SERPER_LENS_URL, 'top_k': self.top_k, 'result_max_px': self.result_max_px, 'store_max_px': self.store_max_px, 'upload_max_px': self.upload_max_px, 'usd_per_credit': self.usd_per_credit, 'image_host': getattr(self.image_host, 'public_base', None), 'web': getattr(self.web_backend, 'pin', None) or {'backend': type(self.web_backend).__name__}}

    @property
    def ledger(self) -> list[dict]:
        with self._lock:
            own = list(self._ledger)
        return own + list(getattr(self.web_backend, 'ledger', None) or [])

    @property
    def cost_usd(self) -> float:
        with self._lock:
            own = sum((e['cost'] for e in self._ledger))
        return own + float(getattr(self.web_backend, 'cost_usd', 0.0) or 0.0)

    def close(self) -> None:
        stop = getattr(self.image_host, 'stop', None)
        if stop:
            stop()

    def web(self, query: str):
        return self.web_backend.web(query)

    def _key(self) -> str:
        key = self.api_key or os.environ.get('SERPER_API_KEY')
        if not key:
            raise FatalToolError('SERPER_API_KEY is not set')
        return key

    def _post_with_retries(self, body: dict) -> tuple[int, bytes]:
        headers = {'X-API-KEY': self._key()}
        status, data = (0, b'')
        for attempt in range(1 + TRANSIENT_RETRIES):
            try:
                status, data = self.post(SERPER_LENS_URL, headers, body)
            except Exception as e:
                status, data = (0, f'{type(e).__name__}: {e}'.encode())
            if status == 200 or (status not in _TRANSIENT and status != 0):
                return (status, data)
            if attempt < TRANSIENT_RETRIES:
                self.sleep(_BACKOFF_S[min(attempt, len(_BACKOFF_S) - 1)])
        return (status, data)

    def _attach(self, hit: dict) -> None:
        for url in (hit.get('image_url'), hit.get('thumbnail_url')):
            if not url:
                continue
            try:
                data = self.fetch(url)
                full, preview, fmt = hit_images(data, self.store_max_px, self.result_max_px)
                hit['image'], hit['preview'] = (full, preview)
                hit['image_bytes'], hit['image_format'] = (data, fmt)
                hit.pop('image_error', None)
                return
            except Exception as e:
                hit['image_error'] = f'{type(e).__name__}: {e}'[:200]

    def image(self, image: Image.Image | None, query: str | None) -> Metered:
        if image is None:
            return Metered([], 0.0, error='image_search needs an image_id; use web_search for a text query')
        key = image_key(image)
        data = encode_upload(image, self.upload_max_px)
        entry = {'kind': 'image', 'key': key, 'upload_bytes': len(data)}
        self.calls.append(entry)
        cost, attempts, hits, payload, status, body = (0.0, 0, [], None, 0, b'')
        while True:
            attempts += 1
            name = hashlib.sha256(f'{key}:{attempts}'.encode()).hexdigest()[:32] + '.jpg'
            url = self.image_host.publish(data, name)
            try:
                status, body = self._post_with_retries({'url': url})
            finally:
                self.image_host.unpublish(name)
            if status != 200:
                break
            try:
                payload = json.loads(body)
            except ValueError:
                return Metered([], cost, error='search failed: Serper returned no JSON', attempts=attempts)
            credits = payload.get('credits')
            credits = int(credits) if isinstance(credits, (int, float)) and credits > 0 else 1
            cost += credits * self.usd_per_credit
            with self._lock:
                self.hard_failures = 0
                self._ledger.append({'kind': 'image', 'cost': credits * self.usd_per_credit, 'credits': credits, 'attempt': attempts, 'utc': datetime.now(timezone.utc).isoformat()})
            hits = _parse_serper_lens(payload, self.top_k)
            if hits or attempts > EMPTY_RETRIES:
                break
            self.sleep(EMPTY_BACKOFF_S)
        entry['attempts'] = attempts
        if status == 200:
            if hits:
                with ThreadPoolExecutor(max_workers=len(hits)) as ex:
                    list(ex.map(self._attach, hits))
            return Metered(hits, cost, raw=payload, attempts=attempts)
        detail = body.decode('utf-8', 'replace')[:200] if isinstance(body, bytes) else str(body)
        if status in _TRANSIENT or status == 0:
            return Metered([], cost, error=f"search failed: Serper HTTP {status or 'error'} after {TRANSIENT_RETRIES} retries ({detail})", attempts=attempts)
        with self._lock:
            self.hard_failures += 1
            n = self.hard_failures
        if n >= HARD_FAILURE_LIMIT:
            raise FatalToolError(f'Serper refused {n} requests in a row (last HTTP {status}: {detail})')
        return Metered([], cost, error=f'search failed: Serper HTTP {status} ({detail})', attempts=attempts)
