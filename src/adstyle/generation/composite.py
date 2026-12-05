"""Aspect-preserving placement and original foreground pixel recompositing."""
import numpy as np
from PIL import Image, ImageFilter

from .masks import extract_foreground, inpaint_masks
from .types import CanvasConfig, ProductCanvas, GenerationError


def prepare_product(product_image, canvas_config=None, *, user_mask=None, remover=None):
    config = canvas_config or CanvasConfig()
    config.validate()
    original, alpha_source = extract_foreground(product_image, user_mask=user_mask, remover=remover)
    bbox = original.getchannel('A').getbbox()
    cropped = original.crop(bbox)
    scale = min(config.width * config.product_scale / cropped.width,
                config.height * config.product_scale / cropped.height)
    size = (max(1, round(cropped.width * scale)), max(1, round(cropped.height * scale)))
    # Premultiplied resampling prevents hidden transparent RGB producing colored fringes.
    placed = cropped.convert('RGBa').resize(size, Image.Resampling.LANCZOS).convert('RGBA')
    if config.feather_radius:
        alpha = np.asarray(placed.getchannel('A')).copy()
        softened = np.asarray(placed.getchannel('A').filter(ImageFilter.GaussianBlur(config.feather_radius)))
        edge = (alpha > 0) & (alpha < 255)
        alpha[edge] = softened[edge]
        placed.putalpha(Image.fromarray(alpha))
    x = round(config.center_xy[0] * config.width - size[0] / 2)
    y = round(config.center_xy[1] * config.height - size[1] / 2)
    if x < 0 or y < 0 or x + size[0] > config.width or y + size[1] > config.height:
        raise GenerationError('product placement out of bounds; clipping is not permitted')
    foreground = Image.new('RGBA', (config.width, config.height))
    foreground.paste(placed, (x, y))  # No mask argument: avoid multiplying alpha twice.
    keep, repaint = inpaint_masks(foreground.getchannel('A'))
    base = Image.new('RGBA', foreground.size, (127, 127, 127, 255))
    canvas = Image.alpha_composite(base, foreground).convert('RGB')
    placement = dict(source_size=list(original.size), crop_box=list(bbox), placed_size=list(size),
                     scale_xy=[size[0]/cropped.width, size[1]/cropped.height], offset_x=x, offset_y=y,
                     feather_radius=config.feather_radius,
                     rembg_alpha_cleanup={'low':5,'high':250} if alpha_source=='rembg' else None,
                     preservation_basis='placed foreground, not pre-resize source',
                     shadows='not synthesized by CPU geometry; contact/lighting require model and human QC')
    return ProductCanvas(canvas, foreground, keep, repaint, placement, alpha_source)


def validate_canvas(canvas):
    images = (canvas.canvas_rgb, canvas.foreground_rgba, canvas.keep_mask, canvas.repaint_mask)
    if any(not isinstance(image, Image.Image) for image in images):
        raise GenerationError('canvas components must be PIL images')
    if len({image.size for image in images}) != 1:
        raise GenerationError('canvas/mask size mismatch')
    if tuple(image.mode for image in images) != ('RGB', 'RGBA', 'L', 'L'):
        raise GenerationError('canvas modes must be RGB/RGBA/L/L')
    keep, repaint = inpaint_masks(canvas.foreground_rgba.getchannel('A'))
    if keep.tobytes() != canvas.keep_mask.tobytes() or repaint.tobytes() != canvas.repaint_mask.tobytes():
        raise GenerationError('inpaint mask inversion/foreground support mismatch')


def composite_product(background, product_canvas):
    validate_canvas(product_canvas)
    if not isinstance(background, Image.Image) or background.size != product_canvas.foreground_rgba.size:
        raise GenerationError('background size mismatch')
    return Image.alpha_composite(background.convert('RGBA'), product_canvas.foreground_rgba).convert('RGB')
