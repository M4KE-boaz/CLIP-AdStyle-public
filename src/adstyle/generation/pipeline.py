"""Generation orchestration: separate backend, fallback, and product compositing."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .composite import composite_product, validate_canvas
from .ip_adapter import load_reference
from .types import BackendOutput, GenerationOptions, GenerationResult, GenerationError, ModelUnavailable


# 'enhance' is the original enhance_prompt text (11/21 ablation: small effect).
# 'clean_neg' targets artifacts seen 11/29 (ghost people, drips, clutter, floating).
ENHANCE_SUFFIX = (', professional product photography, product placed on the surface, soft contact shadow, '
                  'natural lighting, realistic, high detail')
ENHANCE_NEGATIVE = ', blurry, deformed, low quality, extra objects, duplicate, floating, cartoon'
CLEAN_NEGATIVE = (', person, people, human, legs, feet, hands, extra objects, duplicate product, toy, '
                  'clutter, liquid, drip, puddle, smoke, floating, blurry, deformed, low quality, cartoon')
AD_SUFFIX = (', professional e-commerce advertising photo, single product standing on the surface, '
             'eye-level shot, clean uncluttered background, soft natural light, photorealistic, high detail')
PROMPT_PRESETS = {
    'default': ('', ''),
    'enhance': (ENHANCE_SUFFIX, ENHANCE_NEGATIVE),
    'clean_neg': ('', CLEAN_NEGATIVE),
    'ad': (AD_SUFFIX, CLEAN_NEGATIVE),
}


def image_digest(image):
    payload = f'{image.mode}:{image.size}:'.encode() + image.tobytes()
    return hashlib.sha256(payload).hexdigest()


class MockDiffusionBackend:
    """Deterministic CPU diagnostic pattern. Never an AI generation or quality result."""
    is_mock = True

    def __init__(self):
        self.calls = []

    def render(self, product_canvas, prompt, options, reference_image=None):
        options.validate()
        self.calls.append({'seed': options.seed, 'mode': options.mode,
                           'reference_is_image': isinstance(reference_image, Image.Image)})
        width, height = product_canvas.canvas_rgb.size
        rng = np.random.default_rng(options.seed)
        color = rng.integers(30, 200, size=3)
        if options.mode == 'reference':
            color = np.asarray(reference_image.resize((1, 1)), dtype=np.float64)[0, 0]
        gradient = np.linspace(0.5, 1.0, height)[:, None, None]
        values = np.broadcast_to(color * gradient, (height, width, 3)).astype(np.uint8).copy()
        return BackendOutput(Image.fromarray(values), {'backend': 'CPU diagnostic mock',
                             'elapsed_seconds': None, 'peak_vram_mb': None})


def generate_ad(product_canvas, reference_image, style_query, generation_options=None, *, backend):
    options = generation_options or GenerationOptions()
    options.validate()
    validate_canvas(product_canvas)
    if not isinstance(style_query, str) or not style_query.strip():
        raise GenerationError('style query cannot be empty')
    if options.mode == 'reference' and reference_image is None:
        raise GenerationError('reference mode requires an actual image')
    reference = load_reference(reference_image) if reference_image is not None else None
    if options.mode == 'text_only' and reference is not None:
        raise GenerationError('text_only must not receive a reference image')
    source_prompt = style_query
    preset = 'enhance' if options.enhance_prompt else options.prompt_preset
    suffix, negative = PROMPT_PRESETS[preset]
    if suffix:
        style_query = style_query.strip() + suffix
    if negative:
        options = replace(options, negative_prompt=options.negative_prompt + negative)
    metadata = {
        'schema_version': '1.0.0', 'is_mock': backend.is_mock,
        'technical_status': 'NOT_TESTED', 'requested_mode': options.mode,
        'effective_mode': options.mode, 'fallback_reason': None,
        'source_prompt': source_prompt, 'prompt': style_query, 'options': asdict(options), 'placement': product_canvas.placement,
        'canvas_size': list(product_canvas.canvas_rgb.size),
        'alpha_source': product_canvas.alpha_source, 'mask_convention': 'white=regenerate; black=keep',
        'product_pixels_sha256': image_digest(product_canvas.foreground_rgba),
        'reference_pixels_sha256': image_digest(reference) if reference is not None else None,
        'content_leakage_review': 'NOT_REVIEWED', 'naturalness_review': 'NOT_REVIEWED',
    }
    started = time.perf_counter()
    try:
        try:
            output = backend.render(product_canvas, style_query, options, reference)
        except GenerationError as error:
            if options.mode != 'reference' or not options.explicit_fallback:
                raise
            metadata.update(effective_mode='text_only', fallback_reason=str(error))
            output = backend.render(product_canvas, style_query, replace(options, mode='text_only'), None)
        result = composite_product(output.image, product_canvas)
        foreground = np.asarray(product_canvas.foreground_rgba)
        interior = foreground[:, :, 3] == 255
        difference = np.abs(np.asarray(result).astype(np.int16) - foreground[:, :, :3].astype(np.int16))
        max_difference = int(difference[interior].max()) if interior.any() else None
        metadata.update(output.metadata)
        metadata.update(opaque_product_max_abs_diff=max_difference,
                        opaque_product_pixel_count=int(interior.sum()),
                        wall_seconds=time.perf_counter() - started)
        if max_difference not in (0, None):
            raise GenerationError('opaque product preservation failed')
        # A real fallback does not establish reference-conditioned success.
        metadata['technical_status'] = 'NOT_TESTED' if backend.is_mock else (
            'NO-GO' if metadata['fallback_reason'] else 'GO')
        status = 'CPU_MOCK' if backend.is_mock else 'REAL'
        return GenerationResult(result, output.image, metadata, status)
    except GenerationError as exc:
        status = 'BLOCKED' if isinstance(exc, ModelUnavailable) else 'ERROR'
        metadata.update(error=str(exc), wall_seconds=time.perf_counter() - started,
                        technical_status='NOT_TESTED' if status == 'BLOCKED' or backend.is_mock else 'NO-GO')
        return GenerationResult(None, None, metadata, status)


def save_result(result, product_canvas, directory):
    """Create a new result directory so reruns cannot overwrite user artifacts."""
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=False)
    metadata = {**result.metadata, 'status': result.status}
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    product_canvas.canvas_rgb.save(destination / 'canvas.png')
    product_canvas.foreground_rgba.save(destination / 'foreground.png')
    product_canvas.keep_mask.save(destination / 'keep_mask.png')
    product_canvas.repaint_mask.save(destination / 'repaint_mask.png')
    if result.image is not None:
        result.image.save(destination / 'result.png')
        result.background.save(destination / 'background.png')
    return destination
