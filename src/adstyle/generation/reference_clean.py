"""A1 (opt-in): erase the product from a retrieved reference before IP-Adapter conditioning.

Why: IP-Adapter sees the whole reference photo, so a large product inside it leaks into
the generated background (boots, bags, ...). Here only the rembg foreground of the
reference is refilled; every background pixel outside the dilated mask is the original.

Methods
- 'sd'  : SD1.5 inpainting, text-only, generic "empty background" prompt. Fills with
          plausible texture, but may hallucinate a new object (human review needed).
- 'blur': CPU normalized-convolution fill from surrounding colors. No model, never adds
          objects; texture is smeared. IP-Adapter only sees a 224px global embedding,
          so color/lighting may survive well enough. Compare both in the ablation.
          Downside seen 11/29: the smear itself is read as a new object (ghost person).
- 'crop': use the largest product-free square of the reference, resized. Real texture,
          no smear; loses the parts outside the square. Falls back to 'blur' when the
          free square is smaller than crop_min_ratio of the side.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .pipeline import generate_ad, image_digest
from .types import GenerationError, GenerationOptions, ProductCanvas

METHODS = ('sd', 'blur', 'crop')
CLEANED, SKIPPED_NO_FOREGROUND, SKIPPED_MASK_TOO_LARGE = 'CLEANED', 'SKIPPED_NO_FOREGROUND', 'SKIPPED_MASK_TOO_LARGE'
DEFAULT_PROMPT = ('empty background, clean empty surface, nothing on it, no objects, '
                  'professional product photography backdrop, natural lighting')
DEFAULT_NEGATIVE = ('product, object, bottle, box, bag, shoe, person, hand, food, device, '
                    'text, watermark, logo')


@dataclass(frozen=True)
class CleanConfig:
    method: str = 'sd'
    size: int = 512                 # square; center crop matches IP-Adapter's center crop region
    alpha_threshold: int = 32       # rembg alpha above this counts as product
    dilate_px: int = 12             # grow mask to also cover edges/halos/contact shadows
    min_mask_ratio: float = 0.005   # below: nothing to erase -> keep original reference
    max_mask_ratio: float = 0.70    # above: too little background left -> keep original reference
    crop_min_ratio: float = 0.30    # crop: smallest usable free square side / size, else blur
    seed: int = 0
    steps: int = 25
    guidance: float = 7.5
    prompt: str = DEFAULT_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE

    def validate(self):
        if self.method not in METHODS:
            raise GenerationError('reference cleaning method must be sd, blur or crop')
        if type(self.size) is not int or not 64 <= self.size <= 1024 or self.size % 8:
            raise GenerationError('clean size must be 64..1024 and a multiple of 8')
        if type(self.alpha_threshold) is not int or not 0 <= self.alpha_threshold < 255:
            raise GenerationError('alpha_threshold must be 0..254')
        if type(self.dilate_px) is not int or not 0 <= self.dilate_px <= 64:
            raise GenerationError('dilate_px must be 0..64')
        if not (math.isfinite(self.min_mask_ratio) and math.isfinite(self.max_mask_ratio)
                and 0 <= self.min_mask_ratio < self.max_mask_ratio <= 1):
            raise GenerationError('invalid min/max mask ratio')
        if not math.isfinite(self.crop_min_ratio) or not 0 < self.crop_min_ratio <= 1:
            raise GenerationError('crop_min_ratio must be in (0, 1]')
        if type(self.seed) is not int or type(self.steps) is not int or not 1 <= self.steps <= 100:
            raise GenerationError('invalid seed/steps')
        return self

    def key(self):
        """Short, stable id of every parameter that changes the output (cache folder name)."""
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return f'{self.method}-{hashlib.sha256(payload).hexdigest()[:12]}'


@dataclass
class CleanResult:
    image: Image.Image | None   # None = skipped; caller keeps the original reference
    mask: Image.Image | None    # L, 255 = erased (refilled) area
    status: str
    metadata: dict


def fit_reference(reference, size):
    return ImageOps.fit(ImageOps.exif_transpose(reference).convert('RGB'), (size, size),
                        Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def product_mask(fitted, remover, config):
    """Binary L mask (255 = product to erase) of the fitted reference."""
    if remover is None:
        raise GenerationError('reference cleaning needs the local rembg model')
    removed = remover(fitted)
    if not isinstance(removed, Image.Image) or removed.mode != 'RGBA' or removed.size != fitted.size:
        raise GenerationError('rembg must return same-size RGBA')
    threshold = config.alpha_threshold
    mask = removed.getchannel('A').point(lambda v: 255 if v > threshold else 0)
    for _ in range(config.dilate_px):  # 3x3 max filter per step = 1px growth
        mask = mask.filter(ImageFilter.MaxFilter(3))
    return mask


def _box_sum(values, radius):
    """Sum over a (2r+1)^2 window via integral image; values HxW or HxWxC float64."""
    padded = np.pad(values, [(radius + 1, radius)] * 2 + [(0, 0)] * (values.ndim - 2))
    table = padded.cumsum(0).cumsum(1)
    k = 2 * radius + 1
    return table[k:, k:] - table[:-k, k:] - table[k:, :-k] + table[:-k, :-k]


def blur_fill(fitted, mask):
    """Fill mask==255 coarse-to-fine from nearby known pixels (no model, deterministic)."""
    rgb = np.asarray(fitted, dtype=np.float64)
    known = (np.asarray(mask) == 0).astype(np.float64)
    if not known.any():
        raise GenerationError('no background pixels left to fill from')
    out, missing = rgb.copy(), known == 0
    radius = 2
    while missing.any():
        weight = _box_sum(known, radius)
        total = _box_sum(rgb * known[..., None], radius)
        ready = missing & (weight >= 0.05 * (2 * radius + 1) ** 2)
        if radius >= max(mask.size):
            ready = missing & (weight > 0)
        out[ready] = total[ready] / weight[ready, None]
        missing &= ~ready
        radius *= 2
    filled = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
    # Soften the blocky coarse levels inside the hole only.
    smooth = filled.filter(ImageFilter.GaussianBlur(4))
    return Image.composite(smooth, fitted, mask)


def largest_free_square(mask, scale=4):
    """(left, top, side) of the largest square with no product pixel, on a /scale grid.

    A coarse cell counts as free only if all of its pixels are free, so the box is safe.
    """
    m = np.asarray(mask) > 0
    h, w = m.shape
    hs, ws = h // scale, w // scale
    blocked = m[:hs * scale, :ws * scale].reshape(hs, scale, ws, scale).any(axis=(1, 3))
    dp = np.zeros((hs + 1, ws + 1), dtype=np.int32)
    best, where = 0, (0, 0)
    for i in range(1, hs + 1):
        row, up, free = dp[i], dp[i - 1], ~blocked[i - 1]
        for j in range(1, ws + 1):
            if free[j - 1]:
                v = min(up[j], row[j - 1], up[j - 1]) + 1
                row[j] = v
                if v > best:
                    best, where = v, (i - v, j - v)
    return int(where[1]) * scale, int(where[0]) * scale, int(best) * scale  # plain ints for JSON


def crop_fill(fitted, mask, config):
    left, top, side = largest_free_square(mask)
    if side < config.crop_min_ratio * config.size:
        return blur_fill(fitted, mask), {'crop_box': None, 'crop_fallback': 'blur'}
    box = (left, top, left + side, top + side)
    cropped = fitted.crop(box).resize((config.size, config.size), Image.Resampling.LANCZOS)
    return cropped, {'crop_box': list(box), 'crop_fallback': None}


def _sd_fill(fitted, mask, config, backend, device, dtype):
    keep = mask.point(lambda v: 0 if v else 255)
    foreground = fitted.convert('RGBA')
    foreground.putalpha(keep)  # "foreground to preserve" = reference background
    canvas = ProductCanvas(fitted.copy(), foreground, keep, mask.copy(),
                           {'purpose': 'reference_cleaning'}, 'reference_rembg')
    options = GenerationOptions(mode='text_only', seed=config.seed, steps=config.steps,
                                guidance=config.guidance, negative_prompt=config.negative_prompt,
                                device=device, dtype=dtype)
    result = generate_ad(canvas, None, config.prompt, options, backend=backend)
    if result.image is None:
        raise GenerationError('reference cleaning failed: ' + str(result.metadata.get('error')))
    meta = {k: result.metadata.get(k) for k in ('elapsed_seconds', 'peak_vram_mb', 'model_revision',
                                                'opaque_product_max_abs_diff')}
    return result.image, {**meta, 'backend_is_mock': backend.is_mock}


def clean_reference(reference, *, remover, config=None, backend=None, device='cuda', dtype='float16'):
    config = (config or CleanConfig()).validate()
    fitted = fit_reference(reference, config.size)
    mask = product_mask(fitted, remover, config)
    ratio = float(np.count_nonzero(np.asarray(mask)) / (config.size * config.size))
    meta = {'method': config.method, 'config_key': config.key(), 'config': asdict(config),
            'mask_ratio': round(ratio, 4), 'source_pixels_sha256': image_digest(reference.convert('RGB'))}
    if ratio < config.min_mask_ratio:
        return CleanResult(None, mask, SKIPPED_NO_FOREGROUND, {**meta, 'status': SKIPPED_NO_FOREGROUND})
    if ratio > config.max_mask_ratio:
        return CleanResult(None, mask, SKIPPED_MASK_TOO_LARGE, {**meta, 'status': SKIPPED_MASK_TOO_LARGE})
    if config.method == 'blur':
        image, extra = blur_fill(fitted, mask), {}
    elif config.method == 'crop':
        image, extra = crop_fill(fitted, mask, config)
        if extra['crop_box'] is not None:  # a crop is real background, not a refill
            return CleanResult(image, mask, CLEANED, {**meta, **extra, 'status': CLEANED,
                                                      'cleaned_pixels_sha256': image_digest(image)})
    else:
        if backend is None:
            raise GenerationError('sd reference cleaning needs a diffusion backend')
        image, extra = _sd_fill(fitted, mask, config, backend, device, dtype)
    # Background outside the mask must be exactly the fitted original.
    outside = np.asarray(mask) == 0
    if not np.array_equal(np.asarray(image)[outside], np.asarray(fitted)[outside]):
        raise GenerationError('reference background preservation failed')
    return CleanResult(image, mask, CLEANED, {**meta, **extra, 'status': CLEANED,
                                              'cleaned_pixels_sha256': image_digest(image)})


class ReferenceCleanCache:
    """<root>/<config_key>/<safe image_id>.{png,mask.png,json}; validated by source file sha256."""

    def __init__(self, root, config):
        self.config = config.validate()
        self.directory = Path(root) / config.key()

    def _stem(self, image_id):
        if not isinstance(image_id, str) or not image_id or len(image_id) > 200:
            raise GenerationError('invalid image_id for reference cache')
        return re.sub(r'[^A-Za-z0-9_.-]', '_', image_id)

    def get(self, image_id, source_sha256):
        stem = self._stem(image_id)
        record_path = self.directory / f'{stem}.json'
        if not record_path.is_file():
            return None
        try:
            record = json.loads(record_path.read_text())
        except ValueError:
            return None
        if record.get('image_id') != image_id or record.get('source_file_sha256') != source_sha256:
            return None  # gallery file changed or name collision: recompute
        mask_path, image_path = self.directory / f'{stem}.mask.png', self.directory / f'{stem}.png'
        mask = Image.open(mask_path).convert('L') if mask_path.is_file() else None
        if record.get('status') != CLEANED:
            return CleanResult(None, mask, record.get('status'), {**record, 'cache_hit': True})
        if not image_path.is_file():
            return None
        with Image.open(image_path) as image:
            loaded = image.convert('RGB')
        if image_digest(loaded) != record.get('cleaned_pixels_sha256'):
            return None
        return CleanResult(loaded, mask, CLEANED, {**record, 'cache_hit': True})

    def put(self, image_id, source_sha256, result):
        stem = self._stem(image_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        if result.mask is not None:
            _atomic_save(result.mask, self.directory / f'{stem}.mask.png')
        if result.image is not None:
            _atomic_save(result.image, self.directory / f'{stem}.png')
        record = {**result.metadata, 'image_id': image_id, 'source_file_sha256': source_sha256}
        record.pop('cache_hit', None)
        tmp = self.directory / f'.{stem}.json.tmp'
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        os.replace(tmp, self.directory / f'{stem}.json')  # record last: marks entry complete
        return record


def _atomic_save(image, path):
    tmp = path.with_name('.' + path.name + '.tmp')
    image.save(tmp, format='PNG')
    os.replace(tmp, path)
