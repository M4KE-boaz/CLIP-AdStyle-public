"""CPU contracts; no pretrained models or network calls."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from adstyle.generation.masks import extract_foreground, inpaint_masks, LocalRembg
from adstyle.generation.composite import prepare_product, composite_product
from adstyle.generation.pipeline import generate_ad, MockDiffusionBackend, save_result
from adstyle.generation.types import CanvasConfig, GenerationOptions, GenerationError
from adstyle.generation.sd_inpaint import SDInpaintBackend, compatibility_report
from adstyle.generation.ip_adapter import IPAdapterConfig, load_reference


def product():
    image = Image.new('RGBA', (80, 100), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((20, 10, 59, 89), fill=(200, 30, 50, 255))
    return image


def canvas():
    return prepare_product(product(), CanvasConfig(width=64, height=64))


def test_mask_polarity_and_fractional_alpha():
    alpha = Image.fromarray(np.array([[0, 64, 128, 255]], dtype=np.uint8))
    keep, repaint = inpaint_masks(alpha)
    assert np.asarray(keep).ravel().tolist() == [0, 255, 255, 255]
    assert np.asarray(repaint).ravel().tolist() == [255, 0, 0, 0]


def test_crop_placement_and_exact_opaque_product_restore():
    prepared = canvas()
    assert prepared.placement['crop_box'] == [20, 10, 60, 90]
    assert prepared.placement['placed_size'][1] == 42
    result = composite_product(Image.new('RGB', (64, 64), 'blue'), prepared)
    foreground = np.asarray(prepared.foreground_rgba)
    interior = foreground[:, :, 3] == 255
    assert interior.any()
    assert np.array_equal(np.asarray(result)[interior], foreground[:, :, :3][interior])


def test_partial_alpha_blend_is_not_claimed_pixel_identical():
    rgba = Image.new('RGBA', (8, 8), (200, 20, 40, 128))
    prepared = prepare_product(rgba, CanvasConfig(width=64, height=64, product_scale=0.5))
    result = composite_product(Image.new('RGB', (64, 64), (0, 0, 0)), prepared)
    assert result.getpixel((32, 32)) == (100, 10, 20)


def test_rgb_requires_mask_or_remover_and_remover_rgb_is_not_used():
    original = Image.new('RGB', (20, 20), (5, 20, 80))
    with pytest.raises(GenerationError, match='mask|alpha'):
        extract_foreground(original)
    mask = Image.new('L', (20, 20), 0)
    ImageDraw.Draw(mask).rectangle((2, 2, 15, 15), fill=255)
    result, origin = extract_foreground(original, user_mask=mask)
    assert origin == 'user_mask' and result.getpixel((3, 3)) == (5, 20, 80, 255)
    def remover(image):
        changed = Image.new('RGBA', image.size, (255, 255, 255, 0))
        changed.putalpha(mask)
        return changed
    result, origin = extract_foreground(original, remover=remover)
    assert origin == 'rembg' and result.getpixel((3, 3)) == (5, 20, 80, 255)


def test_rembg_failure_and_missing_local_model():
    def broken(image):
        raise RuntimeError('segmentation failure')
    with pytest.raises(GenerationError, match='segmentation failure'):
        extract_foreground(Image.new('RGB', (20, 20)), remover=broken)
    with pytest.raises(GenerationError, match='local'):
        LocalRembg(Path('checkpoints/no-model.onnx'))


def test_exif_orientation_and_transparent_border():
    image = product()
    image.getexif()[274] = 6
    fg, _ = extract_foreground(image)
    assert fg.size == (100, 80)
    assert fg.getbbox() == (10, 20, 90, 60)
    with pytest.raises(GenerationError, match='empty|transparent'):
        prepare_product(Image.new('RGBA', (16, 16)), CanvasConfig())


def test_dimensions_bounds_and_mask_mismatch():
    with pytest.raises(GenerationError, match='size'):
        extract_foreground(product(), user_mask=Image.new('L', (3, 3)))
    with pytest.raises(GenerationError, match='bounds'):
        prepare_product(product(), CanvasConfig(width=64, height=64, center_xy=(0.0, 0.0)))
    with pytest.raises(GenerationError, match='size'):
        composite_product(Image.new('RGB', (8, 8)), canvas())
    with pytest.raises(GenerationError):
        CanvasConfig(width=63).validate()


def test_geometry_feather_keeps_opaque_interior():
    a = prepare_product(product(), CanvasConfig(width=64, height=64, feather_radius=1))
    fg = np.asarray(a.foreground_rgba)
    assert fg[:, :, 3].max() == 255
    out = np.asarray(composite_product(Image.new('RGB', (64, 64)), a))
    assert np.array_equal(out[fg[:, :, 3] == 255], fg[:, :, :3][fg[:, :, 3] == 255])


def test_mock_end_to_end_seed_reference_and_save(tmp_path):
    backend = MockDiffusionBackend()
    options = GenerationOptions(mode='reference', seed=13)
    ref = Image.new('RGB', (20, 30), 'gold')
    result = generate_ad(canvas(), ref, 'black background, soft golden light', options, backend=backend)
    assert result.status == 'CPU_MOCK'
    assert result.metadata['technical_status'] == 'NOT_TESTED'
    assert result.metadata['effective_mode'] == 'reference'
    assert backend.calls[-1]['seed'] == 13
    assert backend.calls[-1]['reference_is_image']
    assert result.metadata['opaque_product_max_abs_diff'] == 0
    second = generate_ad(canvas(), ref, 'black background, soft golden light', options, backend=backend)
    assert result.image.tobytes() == second.image.tobytes()
    destination = tmp_path / 'result'
    save_result(result, canvas(), destination)
    assert Image.open(destination / 'result.png').size == (64, 64)
    assert json.loads((destination / 'metadata.json').read_text())['is_mock'] is True
    with pytest.raises(FileExistsError):
        save_result(result, canvas(), destination)


def test_explicit_fallback_is_labelled_and_not_reference_success():
    class BrokenReference(MockDiffusionBackend):
        def render(self, product_canvas, prompt, options, reference_image=None):
            if options.mode == 'reference':
                raise GenerationError('adapter incompatible')
            return super().render(product_canvas, prompt, options, reference_image)
    opts = GenerationOptions(mode='reference')
    ref = Image.new('RGB', (16, 16))
    result = generate_ad(canvas(), ref, 'studio', opts, backend=BrokenReference())
    assert result.status == 'ERROR' and result.image is None
    result = generate_ad(canvas(), ref, 'studio', replace(opts, explicit_fallback=True), backend=BrokenReference())
    assert result.status == 'CPU_MOCK' and result.metadata['effective_mode'] == 'text_only'
    assert 'adapter incompatible' in result.metadata['fallback_reason']
    assert result.metadata['requested_mode'] == 'reference'


def test_invalid_inputs_never_silently_fallback():
    backend = MockDiffusionBackend()
    with pytest.raises(GenerationError):
        generate_ad(canvas(), None, 'studio', GenerationOptions(mode='reference', explicit_fallback=True), backend=backend)
    with pytest.raises(GenerationError):
        generate_ad(canvas(), np.zeros(512), 'studio', GenerationOptions(mode='reference'), backend=backend)
    with pytest.raises(GenerationError):
        generate_ad(canvas(), None, '  ', GenerationOptions(), backend=backend)
    assert backend.calls == []


def test_local_reference_file_only_and_real_gate(tmp_path):
    path = tmp_path / 'reference.png'
    Image.new('RGB', (8, 8)).save(path)
    assert load_reference(path).size == (8, 8)
    with pytest.raises(GenerationError):
        load_reference(np.ones(512))
    with pytest.raises(GenerationError):
        SDInpaintBackend(tmp_path, revision='a'*40)
    report = compatibility_report()
    assert report['technical_status'] == 'NOT_TESTED'
    assert 'versions' in report


def test_tampered_mask_and_backend_size_are_rejected():
    prepared = canvas()
    prepared.repaint_mask = prepared.keep_mask.copy()
    with pytest.raises(GenerationError, match='inversion'):
        generate_ad(prepared, None, 'studio', GenerationOptions(), backend=MockDiffusionBackend())
    class WrongSize(MockDiffusionBackend):
        def render(self, *args, **kwargs):
            from adstyle.generation.types import BackendOutput
            return BackendOutput(Image.new('RGB', (16, 16)))
    result = generate_ad(canvas(), None, 'studio', GenerationOptions(), backend=WrongSize())
    assert result.status == 'ERROR' and result.image is None


def test_local_adapter_variant_and_encoder_checks(tmp_path):
    config = IPAdapterConfig(tmp_path, 'a'*40)
    with pytest.raises(GenerationError, match='weight'):
        config.validate()
    encoder = tmp_path / 'models/image_encoder'
    encoder.mkdir(parents=True)
    (tmp_path / 'models/ip-adapter_sd15.safetensors').write_bytes(b'mock weight, never loaded')
    (encoder / 'model.safetensors').write_bytes(b'mock encoder, never loaded')
    (encoder / 'config.json').write_text(json.dumps({'model_type':'clip_vision_model','projection_dim':512}))
    with pytest.raises(GenerationError, match='encoder'):
        config.validate()
    with pytest.raises(GenerationError, match='variant'):
        replace(config, weight_name='ip-adapter_sdxl.safetensors').validate()


def test_sd_wrapper_forwards_actual_image_seed_and_unloads_adapter(tmp_path, monkeypatch):
    """Exercise the real wrapper protocol with tiny injected API fakes, no torch."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    import adstyle.generation.sd_inpaint as module
    class FakeGenerator:
        def __init__(self, device): self.device = device
        def manual_seed(self, seed): self.seed = seed; return self
    class FakePipe:
        def __init__(self): self.calls=[]; self.unloads=0
        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(images=[Image.new('RGB', (kwargs['width'],kwargs['height']))],nsfw_content_detected=None)
        def set_ip_adapter_scale(self, scale): self.scale=scale
        def unload_ip_adapter(self): self.unloads+=1
    pipe=FakePipe()
    cuda=SimpleNamespace(reset_peak_memory_stats=lambda:None,synchronize=lambda:None,
        max_memory_allocated=lambda:1024,is_available=lambda:False)
    torch=SimpleNamespace(Generator=FakeGenerator,cuda=cuda,inference_mode=nullcontext,float16='float16')
    backend=SDInpaintBackend(tmp_path,revision='a'*40,allow_real=True,ip_config=object())
    backend._pipe=pipe; backend._torch=torch
    monkeypatch.setattr(backend, '_load', lambda options:None)
    loads=[]
    monkeypatch.setattr(module,'attach_ip_adapter',lambda *args,**kwargs:loads.append(True) or {'ip_adapter_sha256':'mock'})
    (tmp_path/'model_index.json').write_text('{}')
    ref=Image.new('RGB',(16,16),'green')
    opts=GenerationOptions(mode='reference',seed=31,device='cuda',dtype='float16')
    backend.render(canvas(),'studio',opts,ref)
    backend.render(canvas(),'studio',opts,ref)
    assert len(loads)==1
    assert isinstance(pipe.calls[0]['ip_adapter_image'],Image.Image)
    assert 'ip_adapter_image_embeds' not in pipe.calls[0]
    assert pipe.calls[0]['generator'].seed==31
    assert pipe.calls[0]['mask_image'].tobytes()==canvas().repaint_mask.tobytes()
    backend.render(canvas(),'studio',replace(opts,mode='text_only'))
    assert pipe.unloads==1 and 'ip_adapter_image' not in pipe.calls[-1]


def test_failed_sd_load_returns_explicit_error(tmp_path, monkeypatch):
    backend=SDInpaintBackend(tmp_path,revision='a'*40,allow_real=True)
    def fail(options): raise RuntimeError('bad weight shape')
    monkeypatch.setattr(backend,'_load',fail)
    result=generate_ad(canvas(),None,'studio',GenerationOptions(device='cuda'),backend=backend)
    assert result.status=='ERROR'
    assert result.metadata['technical_status']=='NO-GO'
    assert 'bad weight shape' in result.metadata['error']


def test_installed_diffusers_mask_processor_contract_when_available():
    report=compatibility_report()
    if any(report['versions'][name] is None for name in ('torch','diffusers','transformers')):
        pytest.skip('Torch/Diffusers/Transformers absent; runtime mask probe NOT_TESTED')
    assert report['mask_runtime_probe']=='PASS', report


def test_local_ip_loader_uses_local_files_and_freezes_encoder(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import sys
    from adstyle.generation.ip_adapter import attach_ip_adapter
    encoder=tmp_path/'models/image_encoder';encoder.mkdir(parents=True)
    (encoder/'config.json').write_text(json.dumps({'model_type':'clip_vision_model','projection_dim':1024,
        'hidden_size':1280,'patch_size':14,'image_size':224}))
    (encoder/'model.safetensors').write_bytes(b'fixture only')
    (tmp_path/'models/ip-adapter_sd15.safetensors').write_bytes(b'fixture only')
    class FakeModel:
        def eval(self): return self
        def requires_grad_(self, value): self.trainable=value; return self
        def to(self, device): return self
    model=FakeModel(); loads=[]
    class Loader:
        @staticmethod
        def from_pretrained(path,**kwargs): loads.append((path,kwargs));return model
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(CLIPVisionModelWithProjection=Loader))
    class Pipe:
        unet=FakeModel()
        def load_ip_adapter(self,*args,**kwargs): self.arguments=(args,kwargs)
        def set_ip_adapter_scale(self,scale): pass
        def unload_ip_adapter(self): pass
        def register_modules(self,**kwargs): self.encoder=kwargs['image_encoder']
    pipe=Pipe()
    info=attach_ip_adapter(pipe,IPAdapterConfig(tmp_path,'a'*40),torch_dtype='fake-float16',device='cuda')
    assert loads[0][1]['local_files_only'] is True
    assert pipe.arguments[1]['local_files_only'] is True
    assert pipe.arguments[1]['image_encoder_folder'] is None
    assert model.trainable is False and pipe.unet.trainable is False
    assert info['ip_adapter_weight']=='models/ip-adapter_sd15.safetensors'


def test_backend_reuses_loaded_pipeline_but_rejects_dtype_change(tmp_path):
    backend=SDInpaintBackend(tmp_path,revision='a'*40,allow_real=True)
    sentinel=object();backend._pipe=sentinel;backend._runtime_key=('cuda','float16')
    backend._load(GenerationOptions(device='cuda',dtype='float16'))
    assert backend._pipe is sentinel
    with pytest.raises(GenerationError,match='dtype'):
        backend._load(GenerationOptions(device='cuda',dtype='float32'))


def test_rembg_near_opaque_core_is_preserved_not_tinted_by_background():
    original=Image.new('RGB',(20,20),(100,50,30))
    def remover(image):
        result=image.convert('RGBA')
        alpha=Image.new('L',image.size,1)
        ImageDraw.Draw(alpha).rectangle((3,3,16,16),fill=254)
        result.putalpha(alpha)
        return result
    result,_=extract_foreground(original,remover=remover)
    assert result.getpixel((10,10))==(100,50,30,255)
    assert result.getpixel((0,0))[3]==0


def test_prompt_presets_are_opt_in_and_recorded():
    from adstyle.generation.pipeline import PROMPT_PRESETS
    product = Image.new('RGBA', (64, 64))
    ImageDraw.Draw(product).rectangle((16, 16, 48, 48), fill=(200, 30, 30, 255))
    canvas = prepare_product(product, CanvasConfig(width=128, height=128))
    base = GenerationOptions()
    plain = generate_ad(canvas, None, 'warm studio', base, backend=MockDiffusionBackend())
    assert plain.metadata['prompt'] == 'warm studio'
    assert plain.metadata['options']['negative_prompt'] == base.negative_prompt
    for preset, (suffix, negative) in PROMPT_PRESETS.items():
        result = generate_ad(canvas, None, 'warm studio', replace(base, prompt_preset=preset),
                             backend=MockDiffusionBackend())
        assert result.metadata['prompt'] == 'warm studio' + suffix
        assert result.metadata['options']['negative_prompt'] == base.negative_prompt + negative
        assert result.metadata['options']['prompt_preset'] == preset
    old = generate_ad(canvas, None, 'warm studio', replace(base, enhance_prompt=True), backend=MockDiffusionBackend())
    assert old.metadata['prompt'] == 'warm studio' + PROMPT_PRESETS['enhance'][0]
    for bad in (dict(prompt_preset='magic'), dict(prompt_preset='ad', enhance_prompt=True)):
        with pytest.raises(GenerationError):
            replace(base, **bad).validate()
