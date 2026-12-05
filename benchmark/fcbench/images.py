from __future__ import annotations
import base64
import io
from dataclasses import dataclass, field
from PIL import Image
MAX_SEND_PX = 1568
MAX_TOOL_PIXELS = 50000000
Box = tuple[float, float, float, float]

def to_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ('RGBA', 'LA') or 'transparency' in im.info:
        rgba = im.convert('RGBA')
        white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert('RGB')
    return im if im.mode == 'RGB' else im.convert('RGB')

def cap_pixels(im: Image.Image, max_pixels: int=MAX_TOOL_PIXELS) -> Image.Image:
    w, h = im.size
    if w * h <= max_pixels:
        return im
    s = (max_pixels / (w * h)) ** 0.5
    return im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)

def downscale(im: Image.Image, max_px: int=MAX_SEND_PX) -> Image.Image:
    w, h = im.size
    if max(w, h) <= max_px:
        return im
    s = max_px / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)

def encode(im: Image.Image, max_px: int=MAX_SEND_PX, quality: int=90) -> str:
    buf = io.BytesIO()
    downscale(to_rgb(im), max_px).save(buf, format='JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

def denormalize(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    W, H = size
    x, y, w, h = box
    left, top = (int(round(x * W)), int(round(y * H)))
    right, bottom = (int(round((x + w) * W)), int(round((y + h) * H)))
    left, top = (max(0, min(left, W)), max(0, min(top, H)))
    right, bottom = (max(0, min(right, W)), max(0, min(bottom, H)))
    if right <= left or bottom <= top:
        raise ValueError(f'box {box} selects no pixels of a {W}x{H} image')
    return (left, top, right, bottom)

@dataclass
class ImageRegistry:
    images: dict[str, Image.Image] = field(default_factory=dict)
    origin: dict[str, str] = field(default_factory=dict)
    _n: int = 0

    def seed(self, image_id: str, im: Image.Image, origin: str='dataset') -> str:
        self.images[image_id] = im
        self.origin[image_id] = origin
        return image_id

    def add(self, im: Image.Image, origin: str, prefix: str='img') -> str:
        self._n += 1
        image_id = f'{prefix}_{self._n:03d}'
        self.images[image_id] = im
        self.origin[image_id] = origin
        return image_id

    def get(self, image_id: str) -> Image.Image:
        if image_id not in self.images:
            known = ', '.join(sorted(self.images)) or '(none)'
            raise KeyError(f'unknown image_id {image_id!r}; known ids: {known}')
        return self.images[image_id]

    def crop(self, image_id: str, box: Box) -> Image.Image:
        im = self.get(image_id)
        return im.crop(denormalize(box, im.size))

    def manifest(self) -> dict:
        return {i: {'size': list(self.images[i].size), 'origin': self.origin.get(i, '?')} for i in self.images}
