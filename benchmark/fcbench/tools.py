from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol
from PIL import Image
from .images import MAX_TOOL_PIXELS, Box, ImageRegistry, cap_pixels, to_rgb
_BOX = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4, 'description': 'box = [x, y, width, height], normalized 0 to 1 against the image identified by image_id. Origin is the top-left corner of that image.'}
_POINT = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2, 'description': '[x, y], normalized 0 to 1 against the image, origin top-left.'}
MAX_SEARCH_HITS = 5
SEARCH_USAGE_REMINDER = 'You only have limited search times, so please use it wisely.'
FLIP_DIRECTIONS = ('horizontal', 'vertical', 'both')
THRESHOLD_MODES = ('binary', 'otsu', 'adaptive')
MAX_RESIZE_PX = 8000
MAX_CROP_SCALE = 8

def _fn(name: str, description: str, properties: dict, required: list) -> dict:
    return {'type': 'function', 'function': {'name': name, 'description': description, 'parameters': {'type': 'object', 'properties': properties, 'required': required}}}
SCHEMAS = [_fn('resize', 'Adjust the image dimensions to a specified width and height (pixels). The result is assigned a new image_id.', {'image_id': {'type': 'string'}, 'width': {'type': 'integer'}, 'height': {'type': 'integer'}}, ['image_id', 'width', 'height']), _fn('rotate', 'Rotate the entire image by a specified angle (degrees clockwise). The result is assigned a new image_id.', {'image_id': {'type': 'string'}, 'angle': {'type': 'number'}}, ['image_id', 'angle']), _fn('flip', 'Mirror the image horizontally, vertically, or both. The result is assigned a new image_id.', {'image_id': {'type': 'string'}, 'direction': {'type': 'string', 'enum': list(FLIP_DIRECTIONS)}}, ['image_id', 'direction']), _fn('zoom_in', 'Zoom into a specified region: crop it from the image at full resolution, optionally scaled up. The result is assigned a new image_id.', {'image_id': {'type': 'string'}, 'box': _BOX, 'scale': {'type': ['integer', 'null'], 'description': f'optional integer upscale factor, 1..{MAX_CROP_SCALE}'}}, ['image_id', 'box']), _fn('threshold', 'Apply binary, Otsu, or adaptive thresholding to the (grayscaled) image. The result is assigned a new image_id.', {'image_id': {'type': 'string'}, 'mode': {'type': 'string', 'enum': list(THRESHOLD_MODES)}, 'threshold': {'type': ['integer', 'null'], 'description': "0-255 cutoff for mode 'binary' (default 128); ignored for otsu/adaptive"}}, ['image_id', 'mode']), _fn('read_text', 'Extract all visible text (OCR) from the entire image or a specified region.', {'image_id': {'type': 'string'}, 'box': {**_BOX, 'description': _BOX['description'] + ' Optional; omit to read the whole image.'}}, ['image_id']), _fn('describe_image', 'Generate a general natural-language summary of the entire scene.', {'image_id': {'type': 'string'}}, ['image_id']), _fn('describe_region', 'Describes specific visual attributes of a requested region.', {'image_id': {'type': 'string'}, 'box': _BOX}, ['image_id', 'box']), _fn('count_objects', 'Detects and counts objects matching a text description. Returns the count and one box per detected instance.', {'image_id': {'type': 'string'}, 'object_description': {'type': 'string'}}, ['image_id', 'object_description']), _fn('phrase_grounding', 'Localizes image regions that correspond to a natural-language phrase. Returns a list of bounding boxes.', {'image_id': {'type': 'string'}, 'phrase': {'type': 'string'}}, ['image_id', 'phrase']), _fn('image_search', 'Retrieve web results relevant to a query image. Returns summarized passages with their source links. ' + SEARCH_USAGE_REMINDER, {'image_id': {'type': 'string'}}, ['image_id']), _fn('web_search', 'Retrieve web pages, text and metadata relevant to a text query. Returns summarized passages with their source links. ' + SEARCH_USAGE_REMINDER, {'query': {'type': 'string'}}, ['query']), _fn('draw_line', 'Annotate a copy of the image with a straight line between two points. The result is assigned a new image_id.', {'image_id': {'type': 'string'}, 'x1': {'type': 'number'}, 'y1': {'type': 'number'}, 'x2': {'type': 'number'}, 'y2': {'type': 'number'}, 'color': {'type': ['string', 'null']}, 'thickness': {'type': ['integer', 'null']}}, ['image_id', 'x1', 'y1', 'x2', 'y2']), _fn('draw_rectangle', 'Annotate a copy of the image with a bounding box. The result is assigned a new image_id.', {'image_id': {'type': 'string'}, 'box': _BOX, 'color': {'type': ['string', 'null']}}, ['image_id', 'box']), _fn('add_text', 'Annotate a copy of the image with text at a specific coordinate. The result is assigned a new image_id.', {'image_id': {'type': 'string'}, 'text': {'type': 'string'}, 'coord': _POINT}, ['image_id', 'text', 'coord']), _fn('get_today_date', 'Return the current date and day of the week.', {}, [])]
TOOL_NAMES = tuple((s['function']['name'] for s in SCHEMAS))
IMAGE_SEARCH_DESCRIPTIONS = {'serper_lens': 'Retrieve web results relevant to a query image. Returns pages whose images look like it, with their titles and links, and those images; each returned image is assigned a new image_id. ' + SEARCH_USAGE_REMINDER}
TOOL_PROFILES = ('full', 'no_perception', 'none')
PERCEPTION_TOOLS = frozenset({'read_text', 'describe_image', 'describe_region', 'count_objects', 'phrase_grounding'})

def schemas_for(search: str | None, tool_profile: str='full') -> list:
    if tool_profile not in TOOL_PROFILES:
        raise ValueError(f'unknown tool profile {tool_profile!r}')
    if tool_profile == 'none':
        return []
    surface = [s for s in SCHEMAS if tool_profile != 'no_perception' or s['function']['name'] not in PERCEPTION_TOOLS]
    desc = IMAGE_SEARCH_DESCRIPTIONS.get(search or '')
    if desc is None:
        return surface
    out = []
    for s in surface:
        if s['function']['name'] == 'image_search':
            s = {**s, 'function': {**s['function'], 'description': desc}}
        out.append(s)
    return out

@dataclass
class ToolResult:
    text: str
    images: list[tuple[str, Image.Image]] = field(default_factory=list)
    error: bool = False
    cost: float | None = None

@dataclass
class Metered:
    value: object
    cost: float | None = None
    error: str | None = None
    raw: object = None
    attempts: int = 1

def _metered(x) -> Metered:
    return x if isinstance(x, Metered) else Metered(x)

class FatalToolError(RuntimeError):
    pass
SEARCH_TOOLS = frozenset({'web_search', 'image_search'})

class SearchBackend(Protocol):

    def web(self, query: str) -> list[dict] | Metered:
        ...

    def image(self, image: Image.Image | None, query: str | None) -> list[dict] | Metered:
        ...

class TextReader(Protocol):

    def __call__(self, image: Image.Image) -> str:
        ...

class ObjectCounter(Protocol):

    def __call__(self, image: Image.Image, query: str) -> list[tuple[Box, float | None]]:
        ...

class Describer(Protocol):

    def region(self, image: Image.Image, attr: str) -> str | Metered:
        ...

    def scene(self, image: Image.Image) -> str | Metered:
        ...

def _line_width(W: int, H: int) -> int:
    return max(2, round(max(W, H) / 400))

def _font(W: int, H: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=max(14, max(W, H) // 60))
    except TypeError:
        return ImageFont.load_default()

def _format_detections(hits) -> list[str]:
    return [f'  {i}. box=[{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}, {b[3]:.3f}]' + (f' score={s:.2f}' if s is not None else '') for i, (b, s) in enumerate(hits, 1)]

def _detection_cap(count_backend, n_hits: int) -> int | None:
    cap = getattr(count_backend, 'MAX_OBJECTS', None)
    return cap if cap is not None and n_hits >= int(cap) else None

@dataclass
class ToolBox:
    registry: ImageRegistry
    search: SearchBackend
    read: TextReader
    count: ObjectCounter
    describe: Describer | None = None
    schemas: list = field(default_factory=lambda: list(SCHEMAS))
    interceptors: list = field(default_factory=list)
    aliases: dict = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)
    today: str | None = None
    web_hits: int = MAX_SEARCH_HITS

    def available(self) -> tuple[str, ...]:
        return tuple((s['function']['name'] for s in self.schemas))

    def invoke(self, name: str, args: dict) -> ToolResult:
        canonical = self.aliases.get(name, name)
        self.calls.append({'name': name, 'args': args, **({'canonical': canonical} if canonical != name else {})})
        try:
            if name not in self.available():
                res = ToolResult(f'tool {name!r} is not available in this run; available tools: ' + ', '.join(self.available()), error=True)
            else:
                fn = getattr(self, f'_{canonical}', None)
                res = ToolResult(f'unknown tool {name!r}', error=True) if fn is None else fn(**args)
        except FatalToolError:
            raise
        except Exception as e:
            res = ToolResult(f'{type(e).__name__}: {e}', error=True)
        original = res.text
        for icept in self.interceptors:
            res = icept(canonical, args, res)
        if res.text != original:
            self.calls[-1]['perturbed'] = True
            self.calls[-1]['original_text'] = original[:500]
        self.calls[-1]['result_text'] = res.text[:500]
        self.calls[-1]['error'] = res.error
        if res.cost is not None:
            self.calls[-1]['backend_cost'] = res.cost
        return res

    def _resize(self, image_id: str, width: int, height: int) -> ToolResult:
        w, h = (int(width), int(height))
        if not (1 <= w <= MAX_RESIZE_PX and 1 <= h <= MAX_RESIZE_PX):
            raise ValueError(f'width/height must be 1..{MAX_RESIZE_PX}')
        im = self.registry.get(image_id)
        out = cap_pixels(im.resize((w, h), Image.LANCZOS))
        new_id = self.registry.add(out, origin=f'resize({image_id}, {w}x{h})', prefix='tf')
        return ToolResult(f'new image_id: {new_id} ({out.size[0]}x{out.size[1]} px, resized from {im.size[0]}x{im.size[1]})', images=[(new_id, out)])

    def _rotate(self, image_id: str, angle: float) -> ToolResult:
        if angle is None:
            raise ValueError('rotate needs an angle in degrees')
        im = self.registry.get(image_id)
        out = cap_pixels(im.rotate(-float(angle), expand=True, resample=Image.BICUBIC))
        new_id = self.registry.add(out, origin=f'rotate({image_id}, {angle})', prefix='tf')
        return ToolResult(f'new image_id: {new_id} ({out.size[0]}x{out.size[1]} px, rotated {angle}deg clockwise)', images=[(new_id, out)])

    def _flip(self, image_id: str, direction: str) -> ToolResult:
        d = (direction or '').lower().strip()
        if d not in FLIP_DIRECTIONS:
            raise ValueError(f'unknown direction {direction!r}; expected {FLIP_DIRECTIONS}')
        im = self.registry.get(image_id)
        if d == 'horizontal':
            out, detail = (im.transpose(Image.FLIP_LEFT_RIGHT), 'flipped left-right')
        elif d == 'vertical':
            out, detail = (im.transpose(Image.FLIP_TOP_BOTTOM), 'flipped top-bottom')
        else:
            out = im.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM)
            detail = 'flipped both ways (180deg)'
        new_id = self.registry.add(out, origin=f'flip({image_id}, {d})', prefix='tf')
        return ToolResult(f'new image_id: {new_id} ({out.size[0]}x{out.size[1]} px, {detail})', images=[(new_id, out)])

    def _zoom_in(self, image_id: str, box, scale: int | None=None) -> ToolResult:
        crop = self.registry.crop(image_id, tuple(box))
        asked = int(scale) if scale else 1
        if not 1 <= asked <= MAX_CROP_SCALE:
            raise ValueError(f'scale must be 1..{MAX_CROP_SCALE}')
        s = asked
        while s > 1 and crop.size[0] * s * (crop.size[1] * s) > MAX_TOOL_PIXELS:
            s -= 1
        out = crop.resize((crop.size[0] * s, crop.size[1] * s), Image.LANCZOS) if s > 1 else cap_pixels(crop)
        new_id = self.registry.add(out, origin=f'zoom_in({image_id}, {list(box)}, x{s})', prefix='zoom')
        return ToolResult(f'new image_id: {new_id} ({out.size[0]}x{out.size[1]} px, cropped from {image_id} at full resolution' + (f', upscaled x{s}' if s > 1 else '') + (f'; scale reduced from x{asked} to stay within the size limit' if s != asked else '') + ')', images=[(new_id, out)])

    def _threshold(self, image_id: str, mode: str, threshold: int | None=None) -> ToolResult:
        import numpy as np
        m = (mode or '').lower().strip()
        if m not in THRESHOLD_MODES:
            raise ValueError(f'unknown mode {mode!r}; expected {THRESHOLD_MODES}')
        g = np.asarray(to_rgb(self.registry.get(image_id)).convert('L'), dtype=np.uint8)
        if m == 'binary':
            t = 128 if threshold is None else int(threshold)
            if not 0 <= t <= 255:
                raise ValueError('threshold must be 0..255')
            binary, detail = (g > t, f'binary at {t}')
        elif m == 'otsu':
            hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
            w = hist.cumsum()
            mu = (hist * np.arange(256)).cumsum()
            valid = (w > 0) & (w < w[-1])
            var = np.zeros(256)
            var[valid] = (mu[-1] * w[valid] - w[-1] * mu[valid]) ** 2 / (w[valid] * (w[-1] - w[valid]))
            t = int(np.argmax(var))
            binary, detail = (g > t, f'otsu (computed threshold {t})')
        else:
            from PIL import ImageFilter
            r = max(3, min(g.shape) // 50)
            local = np.asarray(Image.fromarray(g).filter(ImageFilter.BoxBlur(r)), dtype=np.int16)
            binary, detail = (g.astype(np.int16) > local - 5, f'adaptive (local mean, radius {r})')
        out = Image.fromarray((binary * 255).astype(np.uint8))
        new_id = self.registry.add(out, origin=f'threshold({image_id}, {m})', prefix='tf')
        return ToolResult(f'new image_id: {new_id} ({out.size[0]}x{out.size[1]} px, thresholded: {detail}; foreground white, background black)', images=[(new_id, out)])

    def _read_text(self, image_id: str, box=None) -> ToolResult:
        from .images import denormalize
        where = 'region' if box is not None else 'image'
        if box is not None:
            full = self.registry.get(image_id)
            l, t, r, b = denormalize(tuple(box), full.size)
            W, H = full.size
            bx, by, bw, bh = (l / W, t / H, (r - l) / W, (b - t) / H)
            im = full.crop((l, t, r, b))
        else:
            im = self.registry.get(image_id)
        lines_fn = getattr(self.read, 'lines', None)
        if lines_fn is None:
            text = self.read(im)
            return ToolResult(text if text.strip() else f'(no text found in this {where})')
        found = lines_fn(im)
        if not found:
            return ToolResult(f'(no text found in this {where})')
        if box is not None:
            found = [((bx + lx * bw, by + ly * bh, lw * bw, lh * bh), txt, s) for (lx, ly, lw, lh), txt, s in found]
        out = [f'{i}. {txt!r}' + (f'  conf={s:.2f}' if s is not None else '') + f'  box=[{b_[0]:.3f}, {b_[1]:.3f}, {b_[2]:.3f}, {b_[3]:.3f}]' for i, (b_, txt, s) in enumerate(found, 1)]
        return ToolResult('\n'.join(out))

    def _describe_image(self, image_id: str) -> ToolResult:
        if self.describe is None:
            return ToolResult('describe_image unavailable: no describer backend configured', error=True)
        m = _metered(self.describe.scene(self.registry.get(image_id)))
        return ToolResult(m.value, cost=m.cost)

    def _describe_region(self, image_id: str, box) -> ToolResult:
        if self.describe is None:
            return ToolResult('describe_region unavailable: no describer backend configured', error=True)
        crop = self.registry.crop(image_id, tuple(box))
        m = _metered(self.describe.region(crop, 'the visual attributes'))
        return ToolResult(m.value, cost=m.cost)

    def _count_objects(self, image_id: str, object_description: str) -> ToolResult:
        hits = self.count(self.registry.get(image_id), object_description)
        cap = _detection_cap(self.count, len(hits))
        lines = [f'count: {len(hits)}  (query: {object_description!r})' + (f'  (reached the detection cap of {cap}; this is a lower bound, not an exact count)' if cap else '')]
        lines += _format_detections(hits)
        if not hits:
            lines.append('  (no instances detected; the object may be absent, too small at this scale, or named differently)')
        return ToolResult('\n'.join(lines))

    def _phrase_grounding(self, image_id: str, phrase: str) -> ToolResult:
        hits = self.count(self.registry.get(image_id), phrase)
        if not hits:
            return ToolResult(f'no regions matching {phrase!r} found')
        cap = _detection_cap(self.count, len(hits))
        lines = [f'{len(hits)} region(s) matching {phrase!r}:' + (f'  (reached the detection cap of {cap}; more may be present)' if cap else '')]
        lines += _format_detections(hits)
        return ToolResult('\n'.join(lines))

    def _web_search(self, query: str) -> ToolResult:
        m = _metered(self.search.web(query))
        if m.error:
            return ToolResult(m.error, error=True, cost=m.cost)
        hits = list(m.value)[:self.web_hits]
        if not hits:
            return ToolResult('no results', cost=m.cost)
        lines = []
        for i, h in enumerate(hits, 1):
            lines.append(f"{i}. {h.get('title', '(untitled)')} — {h.get('url', '?')}")
            body = h.get('summary') or h.get('snippet') or ''
            if body:
                lines.append(f'   {body}')
        return ToolResult('\n'.join(lines)[:1200 * max(5, len(hits))], cost=m.cost)

    def _image_search(self, image_id: str) -> ToolResult:
        im = self.registry.get(image_id)
        m = _metered(self.search.image(im, None))
        if m.error:
            return ToolResult(m.error, error=True, cost=m.cost)
        hits = list(m.value)[:MAX_SEARCH_HITS]
        cost = m.cost
        if not hits:
            return ToolResult('no results', cost=cost)
        lines, attach = ([], [])
        for i, h in enumerate(hits, 1):
            line = f"{i}. {h.get('title', '(untitled)')} — {h.get('url', '?')}"
            if h.get('image') is not None:
                new_id = self.registry.add(h['image'], origin=f'image_search({image_id})', prefix='hit')
                line += f'  [image: {new_id}]'
                attach.append((new_id, h.get('preview') or h['image']))
            lines.append(line)
            body = h.get('summary') or ''
            if body:
                lines.append(f'   {body}')
        return ToolResult('\n'.join(lines)[:6000], images=attach, cost=cost)

    def _draw_line(self, image_id: str, x1: float, y1: float, x2: float, y2: float, color: str | None=None, thickness: int | None=None) -> ToolResult:
        from PIL import ImageDraw
        im = to_rgb(self.registry.get(image_id)).copy()
        W, H = im.size
        lw = int(thickness) if thickness else _line_width(W, H)
        ImageDraw.Draw(im).line([x1 * W, y1 * H, x2 * W, y2 * H], fill=color or 'red', width=lw)
        new_id = self.registry.add(im, origin=f'draw_line({image_id})', prefix='ann')
        return ToolResult(f"new image_id: {new_id} ({W}x{H} px, line [{x1:.3f},{y1:.3f}]->[{x2:.3f},{y2:.3f}], {color or 'red'})", images=[(new_id, im)])

    def _draw_rectangle(self, image_id: str, box, color: str | None=None) -> ToolResult:
        from PIL import ImageDraw
        from .images import denormalize
        im = to_rgb(self.registry.get(image_id)).copy()
        W, H = im.size
        l, t, r, b = denormalize(tuple(box), (W, H))
        ImageDraw.Draw(im).rectangle([l, t, r, b], outline=color or 'red', width=_line_width(W, H))
        new_id = self.registry.add(im, origin=f'draw_rectangle({image_id}, {list(box)})', prefix='ann')
        return ToolResult(f"new image_id: {new_id} ({W}x{H} px, rectangle at {[round(v, 3) for v in box]}, {color or 'red'})", images=[(new_id, im)])

    def _add_text(self, image_id: str, text: str, coord) -> ToolResult:
        from PIL import ImageDraw
        im = to_rgb(self.registry.get(image_id)).copy()
        W, H = im.size
        x, y = coord
        ImageDraw.Draw(im).text((x * W, y * H), str(text)[:80], fill='red', font=_font(W, H))
        new_id = self.registry.add(im, origin=f'add_text({image_id})', prefix='ann')
        return ToolResult(f'new image_id: {new_id} ({W}x{H} px, text {str(text)[:40]!r} at [{x:.3f},{y:.3f}])', images=[(new_id, im)])

    def _get_today_date(self) -> ToolResult:
        if self.today is None:
            from datetime import date
            d = date.today()
            self.today = f"{d.strftime('%A, %B')} {d.day}, {d.year}"
        return ToolResult(self.today)
