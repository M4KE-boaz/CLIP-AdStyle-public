"""Public generation contracts, without heavyweight model imports."""
from dataclasses import dataclass, field
import math
from PIL import Image


class GenerationError(RuntimeError):
    """An explicit input/backend failure; never implies successful generation."""


class ModelUnavailable(GenerationError):
    """Missing permission, local weights, dependencies, or runtime capability."""


@dataclass(frozen=True)
class CanvasConfig:
    width: int = 512
    height: int = 512
    product_scale: float = 0.65
    center_xy: tuple[float, float] = (0.5, 0.5)
    feather_radius: float = 0.0

    def validate(self):
        if any(type(v) is not int or not 64 <= v <= 1024 or v % 8 for v in (self.width, self.height)):
            raise GenerationError('canvas size must be 64..1024 and a multiple of 8')
        if not math.isfinite(self.product_scale) or not 0 < self.product_scale <= 1:
            raise GenerationError('product_scale must be in (0, 1]')
        if len(self.center_xy) != 2 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in self.center_xy):
            raise GenerationError('center_xy must be normalized coordinates')
        if not math.isfinite(self.feather_radius) or not 0 <= self.feather_radius <= 4:
            raise GenerationError('feather_radius must be 0..4')


@dataclass
class ProductCanvas:
    canvas_rgb: Image.Image
    foreground_rgba: Image.Image
    keep_mask: Image.Image
    repaint_mask: Image.Image
    placement: dict
    alpha_source: str


@dataclass(frozen=True)
class GenerationOptions:
    mode: str = 'text_only'
    seed: int = 42
    steps: int = 20
    guidance: float = 7.5
    adapter_scale: float = 0.6
    negative_prompt: str = 'text, watermark, distorted product'
    device: str = 'cpu'
    dtype: str = 'float32'
    explicit_fallback: bool = False
    enhance_prompt: bool = False
    # Opt-in prompt templates (see pipeline.PROMPT_PRESETS); 'default' = query as-is.
    prompt_preset: str = 'default'

    def validate(self):
        if self.mode not in ('text_only', 'reference'):
            raise GenerationError('unknown generation mode')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise GenerationError('seed must be an integer in [0, 2**63)')
        if type(self.steps) is not int or not 1 <= self.steps <= 100:
            raise GenerationError('steps must be 1..100')
        if not math.isfinite(self.guidance) or not 0 <= self.guidance <= 30:
            raise GenerationError('guidance must be 0..30')
        if not math.isfinite(self.adapter_scale) or not 0 <= self.adapter_scale <= 1:
            raise GenerationError('adapter_scale must be 0..1')
        if self.device not in ('cpu', 'cuda') or self.dtype not in ('float32', 'float16'):
            raise GenerationError('unsupported device/dtype')
        if (not isinstance(self.negative_prompt, str) or type(self.explicit_fallback) is not bool
                or type(self.enhance_prompt) is not bool):
            raise GenerationError('invalid negative_prompt/fallback flag')
        if self.prompt_preset not in ('default', 'enhance', 'clean_neg', 'ad'):
            raise GenerationError('unknown prompt_preset')
        if self.enhance_prompt and self.prompt_preset != 'default':
            raise GenerationError('use either enhance_prompt or prompt_preset, not both')


@dataclass
class BackendOutput:
    image: Image.Image
    metadata: dict = field(default_factory=dict)


@dataclass
class GenerationResult:
    image: Image.Image | None
    background: Image.Image | None
    metadata: dict
    status: str
