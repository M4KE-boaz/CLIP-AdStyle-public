"""Explicit product alpha and white-repaint/black-keep masks."""
from pathlib import Path
import hashlib
import inspect
import numpy as np
from PIL import Image, ImageOps

from .types import GenerationError, ModelUnavailable

MAX_INPUT_PIXELS = 20_000_000


def normalized_image(image):
    if not isinstance(image, Image.Image):
        raise GenerationError('input must be a PIL image')
    if not 0 < image.width * image.height <= MAX_INPUT_PIXELS:
        raise GenerationError('input image size exceeds limit')
    return ImageOps.exif_transpose(image).convert('RGBA')


def extract_foreground(image, *, user_mask=None, remover=None, rembg_alpha_thresholds=(5, 250)):
    """Keep original RGB; rembg contributes alpha only.

    User mask is L/white-product in EXIF-normalized image coordinates, same size.
    An existing nontrivial alpha needs no segmentation model.
    """
    rgba = normalized_image(image)
    source_alpha = rgba.getchannel('A')
    if user_mask is not None:
        if not isinstance(user_mask, Image.Image):
            raise GenerationError('user mask must be a PIL image')
        mask = ImageOps.exif_transpose(user_mask).convert('L')
        if mask.size != rgba.size:
            raise GenerationError('user mask size must match EXIF-normalized product size')
        # Respect original transparent areas even with a user-provided mask.
        alpha = Image.fromarray(((np.asarray(mask, dtype=np.uint16) *
                                  np.asarray(source_alpha, dtype=np.uint16) + 127) // 255).astype(np.uint8))
        source = 'user_mask'
    elif source_alpha.getextrema()[0] < 255:
        alpha, source = source_alpha, 'input_alpha'
    elif remover is not None:
        try:
            removed = remover(rgba.convert('RGB'))
            if not isinstance(removed, Image.Image) or removed.mode != 'RGBA' or removed.size != rgba.size:
                raise GenerationError('rembg must return same-size RGBA')
            low, high = rembg_alpha_thresholds
            if not 0 <= low < high <= 255:
                raise GenerationError('invalid rembg alpha cleanup thresholds')
            # Segmentation confidence is not physical transparency. Restore confident
            # opaque interiors (often 254 due to model scaling) and remove tiny noise.
            # Do not apply this policy to user-supplied or pre-existing image alpha.
            alpha = removed.getchannel('A').point(
                lambda value: 0 if value <= low else 255 if value >= high else value)
            source = 'rembg'
        except Exception as exc:
            raise GenerationError(f'rembg failed; supply a user mask: {exc}') from exc
    else:
        raise GenerationError('product needs alpha, a user mask, or a configured local rembg remover')
    if alpha.getbbox() is None:
        raise GenerationError('empty/fully transparent product')
    rgba.putalpha(alpha)
    return rgba, source


def inpaint_masks(alpha):
    if not isinstance(alpha, Image.Image) or alpha.mode != 'L':
        raise GenerationError('alpha must be L image')
    # Protect fractional boundaries too; use the soft alpha only during compositing.
    keep = alpha.point(lambda value: 255 if value > 0 else 0)
    return keep, ImageOps.invert(keep)


class LocalRembg:
    """Lazy cached CPU u2net_custom session, only with a preexisting ONNX file."""
    def __init__(self, model_path):
        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file() or self.model_path.suffix.lower() != '.onnx':
            raise ModelUnavailable('local rembg .onnx model file is required; automatic download disabled')
        self._session = None
        self.model_sha256 = None

    def __call__(self, image):
        try:
            from rembg import remove
            import onnxruntime as ort
            from rembg.sessions.u2net_custom import U2netCustomSession
        except ImportError as exc:
            raise ModelUnavailable('rembg/onnxruntime is not installed') from exc
        if self._session is None:
            # Override the resolver: this class can never invoke rembg's automatic downloader.
            local_path = str(self.model_path)
            class LocalOnlySession(U2netCustomSession):
                @classmethod
                def download_models(cls, *args, **kwargs):
                    return local_path
            self._session = LocalOnlySession('u2net_custom', ort.SessionOptions(),
                                              model_path=local_path, providers=['CPUExecutionProvider'])
            digest = hashlib.sha256()
            with self.model_path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            self.model_sha256 = digest.hexdigest()
        if 'session' not in inspect.signature(remove).parameters:
            raise ModelUnavailable('installed rembg remove API lacks session argument')
        return remove(image, session=self._session)
