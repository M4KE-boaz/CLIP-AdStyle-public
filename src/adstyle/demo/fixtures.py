"""Small demo assets without any optimizer step, training, or downloads."""

from pathlib import Path
from PIL import Image, ImageDraw
from adstyle.utils.artifacts import ROOT, write_json
from .service import DemoConfig
from adstyle.search.retrieve import ModelPaths


def mock_config(directory=ROOT / "results/demo/assets"):
    directory = Path(directory).resolve()
    if not directory.is_relative_to(ROOT):
        raise ValueError("mock assets must remain in project")
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "index"
    if not index.exists():
        from adstyle.clip.fixtures import make_fixture
        from adstyle.clip.dataset import StyleDataset
        from adstyle.clip.model import make_mock_bundle
        from adstyle.search.embed_gallery import build_gallery

        fixture = directory / "fixture"
        if not fixture.exists():
            make_fixture(fixture, ROOT)
        data = StyleDataset(
            fixture / "manifest.jsonl",
            fixture / "captions.jsonl",
            fixture / "splits",
            "test",
            allow_mock=True,
        )
        build_gallery(make_mock_bundle(), data, index, role="demo")
    product = directory / "product.png"
    if not product.exists():
        image = Image.new("RGBA", (240, 360))
        d = ImageDraw.Draw(image)
        d.rounded_rectangle((58, 75, 182, 320), radius=20, fill=(65, 120, 140, 255))
        d.rectangle((90, 32, 150, 95), fill=(30, 40, 50, 255))
        d.rectangle((75, 160, 165, 230), fill=(235, 220, 185, 255))
        image.save(product)
        image.convert("RGB").save(directory / "product_rgb.png")
        image.getchannel("A").save(directory / "product_mask.png")
    paths = ModelPaths(
        "mock/tiny-random-clip",
        "mock-seed-42",
        None,
        None,
        "mock-byte-tokenizer-v1",
        is_mock=True,
    )
    rembg = ROOT / "checkpoints/rembg/u2netp.onnx"
    config = DemoConfig(
        mock=True,
        index_path=index,
        model_paths=paths,
        rembg_model=rembg if rembg.is_file() else None,
        output_dir=directory / "outputs",
    )
    write_json(
        directory / "asset_manifest.json",
        {
            "schema_version": "1.0.0",
            "is_mock": True,
            "model": "tiny random CLIP, untrained",
            "training_executed": False,
            "product": str(product.relative_to(ROOT)),
            "index": str(index.relative_to(ROOT)),
        },
    )
    return config
