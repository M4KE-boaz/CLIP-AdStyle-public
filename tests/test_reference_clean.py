"""A1 reference cleaning: CPU-only contracts (fake rembg, mock diffusion)."""
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from adstyle.generation.pipeline import MockDiffusionBackend, image_digest
from adstyle.generation.reference_clean import (
    CLEANED, SKIPPED_MASK_TOO_LARGE, SKIPPED_NO_FOREGROUND, CleanConfig, ReferenceCleanCache,
    blur_fill, clean_reference, fit_reference, product_mask)
from adstyle.generation.types import GenerationError

BLUE, RED = (40, 90, 200), (220, 20, 20)


def reference(box=(80, 60, 180, 200), size=(256, 256)):
    """Blue backdrop with a red 'product'."""
    image = Image.new('RGB', size, BLUE)
    if box:
        ImageDraw.Draw(image).rectangle(box, fill=RED)
    return image


class RedRemover:
    """Stands in for rembg: alpha = red pixels."""
    def __init__(self):
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        rgb = np.asarray(image.convert('RGB')).astype(int)
        alpha = ((rgb[..., 0] > 150) & (rgb[..., 2] < 100)).astype(np.uint8) * 255
        out = image.convert('RGBA')
        out.putalpha(Image.fromarray(alpha))
        return out


def test_mask_is_dilated_binary_and_fit_is_square():
    config = CleanConfig(method='blur', size=128, dilate_px=4)
    fitted = fit_reference(reference(size=(300, 200)), 128)
    assert fitted.size == (128, 128)
    mask = product_mask(fitted, RedRemover(), config)
    values = np.asarray(mask)
    assert set(np.unique(values)) <= {0, 255}
    plain = product_mask(fitted, RedRemover(), replace(config, dilate_px=0))
    assert values.sum() > np.asarray(plain).sum()  # dilation grows the erased area
    with pytest.raises(GenerationError, match='rembg'):
        product_mask(fitted, None, config)


@pytest.mark.parametrize('method', ['blur', 'sd'])
def test_product_erased_and_background_kept_exactly(method):
    config = CleanConfig(method=method, size=128, dilate_px=3)
    backend = MockDiffusionBackend() if method == 'sd' else None
    result = clean_reference(reference(), remover=RedRemover(), config=config,
                             backend=backend, device='cpu', dtype='float32')
    assert result.status == CLEANED and result.image.size == (128, 128)
    image, mask = np.asarray(result.image), np.asarray(result.mask) > 0
    fitted = np.asarray(fit_reference(reference(), 128))
    assert np.array_equal(image[~mask], fitted[~mask])
    red = (image[..., 0] > 150) & (image[..., 2] < 100)
    assert not red.any()  # no product color left anywhere
    assert result.metadata['cleaned_pixels_sha256'] == image_digest(result.image)
    if method == 'sd':
        # Cleaning is a text-only render: no reference image may be passed to the backend.
        assert backend.calls == [{'seed': 0, 'mode': 'text_only', 'reference_is_image': False}]


def test_blur_fill_uses_surrounding_color():
    fitted = fit_reference(reference(), 128)
    mask = product_mask(fitted, RedRemover(), CleanConfig(method='blur', size=128))
    filled = np.asarray(blur_fill(fitted, mask)).astype(int)
    hole = np.asarray(mask) > 0
    assert np.abs(filled[hole] - np.array(BLUE)).max() <= 2


def test_skips_keep_original_reference():
    remover = RedRemover()
    empty = clean_reference(reference(box=None), remover=remover, config=CleanConfig(method='blur', size=64, dilate_px=2))
    assert empty.status == SKIPPED_NO_FOREGROUND and empty.image is None
    huge = clean_reference(reference(box=(0, 0, 255, 240)), remover=remover,
                           config=CleanConfig(method='blur', size=64, dilate_px=2))
    assert huge.status == SKIPPED_MASK_TOO_LARGE and huge.image is None
    with pytest.raises(GenerationError, match='backend'):
        clean_reference(reference(), remover=remover, config=CleanConfig(method='sd', size=64, dilate_px=2))


def test_config_validation_and_key():
    assert CleanConfig().key() == CleanConfig().key()
    assert CleanConfig(dilate_px=5).key() != CleanConfig().key()
    assert CleanConfig(method='blur').key().startswith('blur-')
    for bad in (dict(method='lama'), dict(size=100), dict(dilate_px=-1),
                dict(min_mask_ratio=0.8, max_mask_ratio=0.5)):
        with pytest.raises(GenerationError):
            CleanConfig(**bad).validate()


def test_cache_roundtrip_and_invalidation(tmp_path):
    config = CleanConfig(method='blur', size=64, dilate_px=2)
    cache = ReferenceCleanCache(tmp_path, config)
    result = clean_reference(reference(), remover=RedRemover(), config=config)
    cache.put('bg60k/123', 'sha-a', result)
    hit = cache.get('bg60k/123', 'sha-a')
    assert hit.status == CLEANED and hit.metadata['cache_hit'] is True
    assert image_digest(hit.image) == image_digest(result.image)
    assert np.array_equal(np.asarray(hit.mask), np.asarray(result.mask))
    assert cache.get('bg60k/123', 'sha-b') is None   # gallery file changed
    assert cache.get('bg60k/999', 'sha-a') is None
    assert ReferenceCleanCache(tmp_path, replace(config, dilate_px=1)).get('bg60k/123', 'sha-a') is None
    skipped = clean_reference(reference(box=None), remover=RedRemover(), config=config)
    cache.put('bg60k/empty', 'sha-c', skipped)
    again = cache.get('bg60k/empty', 'sha-c')
    assert again.status == SKIPPED_NO_FOREGROUND and again.image is None
    # A tampered cached image is never used.
    (cache.directory / 'bg60k_123.png').write_bytes(b'')
    with pytest.raises(Exception):
        cache.get('bg60k/123', 'sha-a')


def test_crop_uses_real_background_and_falls_back_to_blur(tmp_path):
    from adstyle.generation.reference_clean import largest_free_square
    # Product on the right half: the free square must lie in the left half.
    image = Image.new('RGB', (256, 256), BLUE)
    ImageDraw.Draw(image).rectangle((150, 0, 255, 255), fill=RED)
    config = CleanConfig(method='crop', size=128, dilate_px=2)
    result = clean_reference(image, remover=RedRemover(), config=config)
    assert result.status == CLEANED and result.image.size == (128, 128)
    left, top, right, bottom = result.metadata['crop_box']
    assert right - left == bottom - top and not np.asarray(result.mask)[top:bottom, left:right].any()
    assert not ((np.asarray(result.image)[..., 0] > 150)).any()
    assert result.metadata['crop_fallback'] is None
    ReferenceCleanCache(tmp_path, config).put('bg60k/crop', 'sha', result)  # JSON-serializable
    mask = Image.new('L', (64, 64), 0)
    ImageDraw.Draw(mask).rectangle((0, 20, 63, 63), fill=255)
    assert largest_free_square(mask) == (0, 0, 20)
    # Product in the middle leaves no large free square -> blur fallback.
    narrow = clean_reference(reference(box=(30, 30, 225, 225)), remover=RedRemover(),
                             config=CleanConfig(method='crop', size=128, dilate_px=2, max_mask_ratio=0.9))
    assert narrow.metadata['crop_fallback'] == 'blur' and narrow.status == CLEANED
