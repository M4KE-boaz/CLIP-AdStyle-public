"""Integration contracts: no pretrained downloads, optimizer or CUDA calls."""

from dataclasses import replace
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from adstyle.demo.service import (
    DemoService,
    DemoConfig,
    DemoError,
    SearchSession,
    validate_query,
    load_upload,
)
from adstyle.generation.types import CanvasConfig, GenerationOptions


def test_query_language_empty_and_upload_boundary(tmp_path):
    with pytest.raises(DemoError):
        validate_query("")
    with pytest.raises(DemoError, match="English"):
        validate_query("따뜻한 조명")
    with pytest.raises(DemoError):
        load_upload("/etc/passwd", [tmp_path])
    p = tmp_path / "fake.png"
    p.write_text("not an image")
    with pytest.raises(DemoError):
        load_upload(p, [tmp_path])


def test_missing_assets_is_blocked_without_mock_fallback(tmp_path):
    service = DemoService(DemoConfig(root=tmp_path))
    assert service.readiness()["search"]["status"] == "BLOCKED"
    with pytest.raises(DemoError, match="미준비"):
        service.search("Warm studio")


@pytest.fixture
def ready(tmp_path):
    from adstyle.demo.fixtures import mock_config

    config = mock_config(tmp_path / "assets")
    return DemoService(replace(config, rembg_model=None)), config


def test_upload_search_select_generate_save_and_preservation(ready):
    service, config = ready
    product = load_upload(
        config.index_path.parent / "product.png", [config.index_path.parent]
    )
    session = service.search("Warm geometric studio")
    assert len(session.hits) == 5 and session.status == "CPU_MOCK"
    assert all(h.image_path.is_file() for h in session.hits)
    chosen = service.select(session, 1)
    out = service.generate(
        product, session.query, session, 1, options=GenerationOptions(mode="reference")
    )
    assert (
        out.result.status == "CPU_MOCK" and out.reference.tobytes() == chosen.tobytes()
    )
    assert out.result.metadata["selected_image_id"] == session.hits[1].image_id
    assert out.result.metadata["reference_file_sha256"] == session.reference_hashes[1]
    fg = np.asarray(out.product_canvas.foreground_rgba)
    result = np.asarray(out.result.image)
    assert np.array_equal(fg[:, :, :3][fg[:, :, 3] == 255], result[fg[:, :, 3] == 255])
    assert out.image_file.is_file() and out.metadata_file.is_file()
    assert out.preview.size == (512, 544) and out.result.image.size == (512, 512)
    assert (
        out.product_canvas.keep_mask.size
        == out.product_canvas.repaint_mask.size
        == (512, 512)
    )
    assert "CPU_MOCK" in out.message and "CPU_MOCK" in out.image_file.name


class FakeTranslator:
    def __init__(self, mapping):
        self.mapping, self.calls = mapping, []

    def translate(self, text):
        self.calls.append(text)
        return self.mapping[text]


def test_korean_query_is_translated_before_search_and_generation(ready):
    _, config = ready
    translator = FakeTranslator({"따뜻한 조명의 기하학 스튜디오": "Warm geometric studio light"})
    seen = []

    def retriever(query, k, index_path, model_paths):
        seen.append(query)
        from adstyle.search.retrieve import retrieve_styles

        return retrieve_styles(query, k, index_path, model_paths)

    service = DemoService(
        replace(config, rembg_model=None), retriever=retriever, translator=translator
    )
    session = service.search("따뜻한 조명의 기하학 스튜디오")
    assert seen == ["Warm geometric studio light"]
    assert session.query == "Warm geometric studio light"
    assert session.source_query == "따뜻한 조명의 기하학 스튜디오"
    product = load_upload(
        config.index_path.parent / "product.png", [config.index_path.parent]
    )
    out = service.generate(
        product,
        "따뜻한 조명의 기하학 스튜디오",
        session,
        0,
        options=GenerationOptions(mode="reference"),
    )
    assert out.result.status == "CPU_MOCK"
    # English queries never call the translator.
    service.search("Warm geometric studio")
    assert translator.calls.count("Warm geometric studio") == 0


def test_korean_query_rejected_without_translator(ready):
    service, _ = ready
    with pytest.raises(DemoError, match="English"):
        service.search("따뜻한 조명")


def test_translation_that_keeps_hangul_is_rejected(ready):
    _, config = ready
    service = DemoService(
        replace(config, rembg_model=None),
        translator=FakeTranslator({"따뜻한 조명": "따뜻한 light"}),
    )
    with pytest.raises(DemoError, match="English"):
        service.search("따뜻한 조명")


def test_seed_reproducibility_rgb_mask_and_default_top1(ready):
    service, config = ready
    folder = config.index_path.parent
    with Image.open(folder / "product_rgb.png") as im:
        product = im.copy()
    with Image.open(folder / "product_mask.png") as im:
        mask = im.copy()
    session = service.search("Minimal light studio")
    a = service.generate(
        product,
        session.query,
        session,
        options=GenerationOptions(mode="reference"),
        user_mask=mask,
    )
    b = service.generate(
        product,
        session.query,
        session,
        options=GenerationOptions(mode="reference"),
        user_mask=mask,
    )
    assert a.result.image.tobytes() == b.result.image.tobytes()
    assert a.directory != b.directory
    assert a.result.metadata["selected_image_id"] == session.hits[0].image_id
    assert a.result.metadata["options"] == b.result.metadata["options"]
    assert a.result.metadata["alpha_source"] == "user_mask"
    with pytest.raises(DemoError, match="alpha"):
        service.generate(product, "Warm light")
    with pytest.raises(DemoError, match="bounds"):
        service.generate(
            product,
            "Warm light",
            canvas=CanvasConfig(product_scale=0.8, center_xy=(0.25, 0.25)),
            user_mask=mask,
        )
    with pytest.raises(DemoError, match="match"):
        service.generate(product, "Warm light", user_mask=Image.new("L", (1, 1), 255))


def test_stale_query_index_revision_missing_files_and_selection(ready):
    import json

    service, config = ready
    session = service.search("Warm studio")
    with pytest.raises(DemoError):
        service.select(session, 99)
    product = Image.open(config.index_path.parent / "product.png")
    with pytest.raises(DemoError, match="다시 검색"):
        service.generate(
            product, "Cool studio", session, options=GenerationOptions(mode="reference")
        )
    path = config.index_path / "index_meta.json"
    original = path.read_text()
    meta = json.loads(original)
    meta["base_model_revision"] = "wrong"
    path.write_text(json.dumps(meta))
    with pytest.raises(DemoError, match="mismatch"):
        service.search("Warm studio")
    with pytest.raises(DemoError, match="변경"):
        service.select(session)
    path.write_text(original)
    session.hits[0].image_path.unlink()
    with pytest.raises(DemoError):
        service.search("Warm studio")
    product.close()


def test_fallback_is_explicit_and_separate_experiment(ready):
    from adstyle.generation.pipeline import MockDiffusionBackend
    from adstyle.generation.types import GenerationError

    class BrokenReference(MockDiffusionBackend):
        def render(self, pc, prompt, opts, reference_image=None):
            if opts.mode == "reference":
                raise GenerationError("IP adapter conflict (test)")
            return super().render(pc, prompt, opts, reference_image)

    _, config = ready
    service = DemoService(config, backend=BrokenReference())
    session = service.search("Warm light")
    product = Image.open(config.index_path.parent / "product.png")
    with pytest.raises(DemoError, match="adapter conflict"):
        service.generate(
            product, session.query, session, options=GenerationOptions(mode="reference")
        )
    out = service.generate(
        product,
        session.query,
        session,
        options=GenerationOptions(mode="reference", explicit_fallback=True),
    )
    assert out.result.metadata["experiment_group"] == "fallback_text_only"
    assert "FALLBACK" in out.message and out.result.metadata["fallback_reason"]
    product.close()


def test_real_generation_and_reference_are_disabled_without_approval(ready):
    _, config = ready
    real = DemoService(replace(config, mock=False, gpu_approved=False))
    readiness = real.readiness()
    assert (
        readiness["reference"]["status"]
        == readiness["text_only"]["status"]
        == "BLOCKED"
    )
    with pytest.raises(DemoError, match="승인"):
        real.generate(Image.new("RGBA", (10, 10)), "Warm light")


def test_upload_exif_limits_and_symlink(tmp_path):
    im = Image.new("RGB", (30, 10), "white")
    exif = im.getexif()
    exif[274] = 6
    im.save(tmp_path / "rotated.jpg", exif=exif)
    assert load_upload(tmp_path / "rotated.jpg", [tmp_path]).size == (10, 30)
    with pytest.raises(DemoError, match="megapixel"):
        load_upload(tmp_path / "rotated.jpg", [tmp_path], max_pixels=100)
    with pytest.raises(DemoError, match="20 MB"):
        load_upload(tmp_path / "rotated.jpg", [tmp_path], max_bytes=1)
    (tmp_path / "evil.png").symlink_to("/etc/passwd")
    with pytest.raises(DemoError, match="경로"):
        load_upload(tmp_path / "evil.png", [tmp_path])


def test_app_has_separate_buttons_and_no_trainer_import(ready):
    import ast
    import app

    service, _ = ready
    demo = app.create_app(service)
    config = demo.get_config_file()
    labels = [
        c["props"].get("value", "")
        for c in config["components"]
        if c["type"] == "button"
    ]
    assert any("Search Top-5" in x for x in labels) and any(
        "Generate" in x for x in labels
    )
    source = Path(app.__file__).read_text()
    tree = ast.parse(source)
    assert not any(
        isinstance(n, ast.ImportFrom) and "trainer" in (n.module or "")
        for n in ast.walk(tree)
    )
    assert "CPU MOCK" in source


def test_rgba_does_not_require_missing_optional_rembg(ready):
    _, config = ready
    service = DemoService(
        replace(config, rembg_model=config.root / "checkpoints/absent.onnx")
    )
    with Image.open(config.index_path.parent / "product.png") as product:
        out = service.generate(product, "Warm light")
    assert out.result.metadata["alpha_source"] == "input_alpha"


def test_mock_report_cannot_enable_real_reference(ready, monkeypatch):
    import json

    _, config = ready
    ip = config.index_path.parent / "fake-ip"
    encoder = ip / "models/image_encoder"
    encoder.mkdir(parents=True)
    (ip / "models/ip-adapter_sd15.safetensors").write_bytes(
        b"fixture only, never loaded"
    )
    (encoder / "model.safetensors").write_bytes(b"fixture only, never loaded")
    (encoder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "clip_vision_model",
                "projection_dim": 1024,
                "hidden_size": 1280,
                "patch_size": 14,
                "image_size": 224,
            }
        )
    )
    proof = ip / "proof.json"
    proof.write_text(
        json.dumps({"diffusion_mode": "CPU_MOCK", "technical_status": "GO"})
    )
    service = DemoService(
        replace(
            config,
            mock=False,
            ip_dir=ip,
            ip_revision="a" * 40,
            reference_validation=proof,
        )
    )
    monkeypatch.setattr(service, "_generation_ready", lambda: None)
    with pytest.raises(DemoError, match="REAL / GO"):
        service._reference_ready()


def test_unprepared_real_ui_disables_generation_and_reference():
    import app

    demo = app.create_app(DemoService(DemoConfig()))
    components = demo.get_config_file()["components"]
    button = next(
        c for c in components if c["props"].get("elem_id") == "generate_button"
    )
    mode = next(c for c in components if c["props"].get("elem_id") == "generation_mode")
    assert button["props"]["interactive"] is False
    assert all("reference" not in str(x) for x in mode["props"]["choices"])


def test_search_versions_switch_and_stale_session(ready):
    from adstyle.demo.service import SearchVersion

    _, config = ready
    versions = (
        SearchVersion("a", "Model A", config.index_path, config.model_paths),
        SearchVersion("b", "Model B", config.index_path, config.model_paths),
    )
    service = DemoService(replace(config, rembg_model=None, search_versions=versions))
    assert service.versions() == [("Model A", "a"), ("Model B", "b")]
    assert service.active_version.name == "a"
    session = service.search("Warm studio")
    assert session.version == "a"
    service.set_version("b")
    with pytest.raises(DemoError, match="버전"):
        service.select(session)
    assert service.search("Warm studio").version == "b"
    with pytest.raises(DemoError, match="버전"):
        service.set_version("missing")


def test_search_version_baseline_must_be_explicit():
    from adstyle.demo.service import _parse_version

    model = {
        "base_model_id": "openai/clip-vit-base-patch32",
        "base_model_revision": "a" * 40,
        "processor_revision": "a" * 40,
        "adapter_path": None,
        "adapter_sha256": None,
    }
    raw = {"name": "base", "index_path": "indexes/x", "model_paths": model}
    with pytest.raises(DemoError, match="baseline"):
        _parse_version(raw)
    assert _parse_version({**raw, "baseline": True}).baseline is True
    with pytest.raises(DemoError, match="name"):
        _parse_version({**raw, "name": "../x", "baseline": True})


def test_app_shows_version_selector_only_with_multiple_versions(ready):
    import app
    from adstyle.demo.service import SearchVersion

    service, config = ready
    single = app.create_app(service).get_config_file()["components"]
    pick = next(c for c in single if c["props"].get("elem_id") == "search_version")
    assert pick["props"]["visible"] is False
    versions = tuple(
        SearchVersion(n, n.upper(), config.index_path, config.model_paths)
        for n in ("a", "b")
    )
    multi = app.create_app(
        DemoService(replace(config, rembg_model=None, search_versions=versions))
    ).get_config_file()["components"]
    pick = next(c for c in multi if c["props"].get("elem_id") == "search_version")
    assert pick["props"]["visible"] is True
    assert [c[1] for c in pick["props"]["choices"]] == ["a", "b"]


def test_reference_cleaning_is_opt_in_cached_and_recorded(ready):
    """A1: off by default; blur cleaning replaces only the IP-Adapter input and is cached."""
    from tests.test_reference_clean import RedRemover

    service, config = ready
    product = load_upload(
        config.index_path.parent / "product.png", [config.index_path.parent]
    )
    service.config = replace(
        service.config, reference_clean_dir=config.index_path.parent / "reference-clean"
    )
    session = service.search("Warm studio")
    service._remover = RedRemover()
    plain = service.generate(product, "Warm studio", session, 0, options=GenerationOptions(mode="reference"))
    assert plain.result.metadata["reference_cleaning"] is None
    assert not (plain.directory / "cleaned_reference.png").exists()
    with pytest.raises(DemoError, match="reference_cleaning"):
        service.generate(product, "Warm studio", session, 0,
                         options=GenerationOptions(mode="reference"), reference_cleaning="lama")
    runs = [
        service.generate(product, "Warm studio", session, 0,
                         options=GenerationOptions(mode="reference"), reference_cleaning="blur")
        for _ in range(2)
    ]
    first, second = (r.result.metadata["reference_cleaning"] for r in runs)
    assert first["method"] == "blur" and first["cache_hit"] is False
    assert second["cache_hit"] is True and second["config_key"] == first["config_key"]
    assert (runs[0].directory / "selected_reference.png").is_file()
    assert (runs[0].directory / "reference_clean_mask.png").is_file()
    if first["applied"]:
        assert (runs[0].directory / "cleaned_reference.png").is_file()
        assert runs[0].result.metadata["reference_pixels_sha256"] == first["cleaned_pixels_sha256"]
    # The original file identity is still what the session selected.
    assert runs[0].result.metadata["reference_file_sha256"] == session.reference_hashes[0]
