"""SD1.5 IP-Adapter checkpoint contract; inputs are decoded reference images."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from PIL import Image, ImageOps
from .types import GenerationError, ModelUnavailable

IP_REPO = 'h94/IP-Adapter'
IP_WEIGHT = 'ip-adapter_sd15.safetensors'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_reference(value):
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, (str, Path)) and Path(value).is_file():
        with Image.open(value) as source:
            if source.width * source.height > 20_000_000:
                raise GenerationError('reference image is too large')
            return ImageOps.exif_transpose(source).convert('RGB')
    else:
        raise GenerationError('reference must be a local image file or PIL image; embeddings are forbidden')
    if image.width * image.height > 20_000_000:
        raise GenerationError('reference image is too large')
    return ImageOps.exif_transpose(image).convert('RGB')


@dataclass(frozen=True)
class IPAdapterConfig:
    directory: Path
    revision: str
    weight_name: str = IP_WEIGHT

    def validate(self):
        directory = Path(self.directory)
        if not re.fullmatch(r'[a-f0-9]{40}', self.revision or ''):
            raise ModelUnavailable('IP-Adapter revision must be a pinned 40-character commit')
        if self.weight_name != IP_WEIGHT:
            raise ModelUnavailable('only the documented SD1.5 base IP-Adapter variant is supported')
        if not (directory / 'models' / self.weight_name).is_file():
            raise ModelUnavailable('local IP-Adapter weight missing; downloads disabled')
        encoder = directory / 'models/image_encoder'
        if not (encoder / 'config.json').is_file() or not any(encoder.glob('*.safetensors')):
            raise ModelUnavailable('local SD1.5 IP-Adapter image_encoder safetensors/config missing')
        config = json.loads((encoder / 'config.json').read_text())
        expected = {'model_type': 'clip_vision_model', 'projection_dim': 1024,
                    'hidden_size': 1280, 'patch_size': 14, 'image_size': 224}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ModelUnavailable('image_encoder config is not the documented SD1.5 ViT-H encoder')
        return encoder


def attach_ip_adapter(pipeline, config, *, torch_dtype, device):
    """Load only validated local files; leave heavyweight imports outside CPU paths."""
    encoder_dir = config.validate()
    for name in ('load_ip_adapter', 'set_ip_adapter_scale', 'unload_ip_adapter'):
        if not callable(getattr(pipeline, name, None)):
            raise ModelUnavailable(f'installed pipeline lacks {name}')
    from transformers import CLIPVisionModelWithProjection
    encoder = CLIPVisionModelWithProjection.from_pretrained(
        str(encoder_dir), local_files_only=True, use_safetensors=True,
        torch_dtype=torch_dtype,
    ).to(device)
    encoder.eval().requires_grad_(False)
    pipeline.register_modules(image_encoder=encoder)
    pipeline.load_ip_adapter(str(config.directory), subfolder='models', weight_name=config.weight_name,
                             image_encoder_folder=None, local_files_only=True)
    pipeline.unet.eval().requires_grad_(False)
    return {'ip_adapter_repo': IP_REPO, 'ip_adapter_revision': config.revision,
            'ip_adapter_weight': 'models/' + config.weight_name,
            'ip_adapter_sha256': file_sha256(Path(config.directory) / 'models' / config.weight_name),
            'image_encoder': 'models/image_encoder',
            'image_encoder_config_sha256': file_sha256(encoder_dir / 'config.json')}
