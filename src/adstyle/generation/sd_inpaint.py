"""Lazy, local-only SD1.5 inpainting. Real execution requires explicit approval."""
import importlib.metadata
import inspect
import json
from pathlib import Path
import re
import time

from PIL import Image

from .composite import validate_canvas
from .ip_adapter import attach_ip_adapter, file_sha256, load_reference
from .types import BackendOutput, GenerationError, ModelUnavailable

SD_MODEL_ID = 'stable-diffusion-v1-5/stable-diffusion-inpainting'


def compatibility_report():
    """Inspect installed APIs and mask conversion, without downloading/loading weights."""
    report = {'technical_status': 'NOT_TESTED', 'versions': {}, 'api_status': 'BLOCKED',
              'mask_convention': 'white=regenerate; black=keep',
              'mask_runtime_probe': 'NOT_TESTED', 'weights_loaded': False, 'issues': []}
    for package in ('torch', 'diffusers', 'transformers', 'rembg', 'onnxruntime', 'Pillow', 'numpy'):
        try:
            report['versions'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report['versions'][package] = None
    missing = [name for name in ('torch', 'diffusers', 'transformers') if report['versions'][name] is None]
    if missing:
        report['issues'].append('missing dependencies: ' + ', '.join(missing))
        return report
    try:
        from diffusers import StableDiffusionInpaintPipeline
        from diffusers.image_processor import VaeImageProcessor
        signature = inspect.signature(StableDiffusionInpaintPipeline.__call__)
        required = {'image', 'mask_image', 'ip_adapter_image', 'generator', 'width', 'height',
                    'num_inference_steps', 'guidance_scale', 'negative_prompt'}
        if not required <= signature.parameters.keys():
            raise ModelUnavailable('installed inpaint call signature is incompatible')
        for method in ('load_ip_adapter', 'set_ip_adapter_scale', 'unload_ip_adapter'):
            if not hasattr(StableDiffusionInpaintPipeline, method):
                raise ModelUnavailable('installed pipeline lacks ' + method)
        mask = Image.new('L', (8, 8), 0)
        mask.paste(255, (4, 0, 8, 8))
        processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False,
                                      do_binarize=True, do_convert_grayscale=True)
        values = processor.preprocess(mask, height=8, width=8)
        if values[0, 0, 0, 0].item() != 0 or values[0, 0, 0, 7].item() != 1:
            raise ModelUnavailable('installed mask processor inverts/changes black-white convention')
        report.update(api_status='API_PROBE_PASS_WEIGHTS_NOT_TESTED', mask_runtime_probe='PASS',
                      inpaint_signature=str(signature))
    except Exception as exc:
        report['issues'].append(f'{type(exc).__name__}: {exc}')
    return report


class SDInpaintBackend:
    is_mock = False

    def __init__(self, directory, *, revision, allow_real=False, ip_config=None):
        if not allow_real:
            raise ModelUnavailable('real model execution requires explicit GPU approval')
        if not re.fullmatch(r'[a-f0-9]{40}', revision or ''):
            raise ModelUnavailable('SD revision must be a pinned 40-character commit')
        self.directory = Path(directory).resolve()
        self.revision, self.ip_config = revision, ip_config
        self._pipe = self._torch = None
        self._adapter_loaded = False
        self._adapter_metadata = {}
        self._runtime_key = None
        self.load_count = 0

    def close(self):
        self._pipe = None
        self._adapter_loaded = False
        self._adapter_metadata = {}
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def _load(self, options):
        if options.device != 'cuda':
            raise ModelUnavailable('real smoke is restricted to the approved Linux/NVIDIA CUDA environment')
        runtime_key = (options.device, options.dtype)
        if self._pipe is not None:
            if self._runtime_key != runtime_key:
                raise GenerationError('device/dtype changed; close backend before reconfiguration')
            return
        report = compatibility_report()
        if report['api_status'] == 'BLOCKED':
            raise ModelUnavailable('; '.join(report['issues']))
        if not (self.directory / 'model_index.json').is_file():
            raise ModelUnavailable('local SD1.5 pipeline directory missing; downloads disabled')
        try:
            unet_config = json.loads((self.directory / 'unet/config.json').read_text())
        except (OSError, ValueError) as exc:
            raise ModelUnavailable('local inpaint UNet config missing/invalid') from exc
        if unet_config.get('in_channels') != 9 or unet_config.get('cross_attention_dim') != 768:
            raise ModelUnavailable('checkpoint is not the supported SD1.5 9-channel inpaint architecture')
        import torch
        from diffusers import StableDiffusionInpaintPipeline
        if not torch.cuda.is_available():
            raise ModelUnavailable('CUDA unavailable')
        dtype = getattr(torch, options.dtype)
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            str(self.directory), local_files_only=True, use_safetensors=True, torch_dtype=dtype,
        ).to(options.device)
        # Keep pipeline safety handling intact; no fine-tuning or optimizer exists here.
        for component in pipe.components.values():
            if isinstance(component, torch.nn.Module):
                component.eval().requires_grad_(False)
        self._pipe, self._torch = pipe, torch
        self._runtime_key = runtime_key
        self.load_count += 1

    def render(self, product_canvas, prompt, options, reference_image=None):
        options.validate()
        validate_canvas(product_canvas)
        if options.mode == 'reference':
            if reference_image is None:
                raise GenerationError('reference mode needs an actual reference image')
            reference_image = load_reference(reference_image)
        try:
            self._load(options)
            if options.mode == 'reference':
                if self.ip_config is None:
                    raise ModelUnavailable('IP-Adapter local configuration is missing')
                if not self._adapter_loaded:
                    self._adapter_metadata = attach_ip_adapter(
                        self._pipe, self.ip_config, torch_dtype=getattr(self._torch, options.dtype),
                        device=options.device,
                    )
                    self._adapter_loaded = True
                self._pipe.set_ip_adapter_scale(options.adapter_scale)
            elif self._adapter_loaded:
                # True baseline: remove the adapter rather than silently using scale=0.
                self._pipe.unload_ip_adapter()
                self._adapter_loaded = False
                self._adapter_metadata = {}
            width, height = product_canvas.canvas_rgb.size
            kwargs = dict(prompt=prompt, negative_prompt=options.negative_prompt,
                          image=product_canvas.canvas_rgb, mask_image=product_canvas.repaint_mask,
                          width=width, height=height, num_inference_steps=options.steps,
                          guidance_scale=options.guidance, strength=1.0,
                          generator=self._torch.Generator(device=options.device).manual_seed(options.seed))
            if options.mode == 'reference':
                kwargs['ip_adapter_image'] = reference_image
            self._torch.cuda.reset_peak_memory_stats()
            self._torch.cuda.synchronize()
            started = time.perf_counter()
            with self._torch.inference_mode():
                output = self._pipe(**kwargs)
            self._torch.cuda.synchronize()
            if any(getattr(output, 'nsfw_content_detected', None) or []):
                raise GenerationError('pipeline flagged generated output; result not delivered')
            return BackendOutput(output.images[0], {
                'base_model_id': SD_MODEL_ID, 'model_revision': self.revision,
                'local_model_index_sha256': file_sha256(self.directory / 'model_index.json'),
                'device': options.device, 'dtype': options.dtype, 'load_count': self.load_count,
                'elapsed_seconds': time.perf_counter() - started,
                'peak_vram_mb': self._torch.cuda.max_memory_allocated() / 1024**2,
                **self._adapter_metadata,
            })
        except Exception as exc:
            # Adapter load can partially mutate attention processors. Discard before fallback.
            self.close()
            if isinstance(exc, GenerationError):
                raise
            raise GenerationError(f'{type(exc).__name__}: {exc}') from exc
