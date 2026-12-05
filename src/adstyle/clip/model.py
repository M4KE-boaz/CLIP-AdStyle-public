"""CLIP model inspection, PEFT adapter lifecycle, and explicit mock architecture."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import CLIPConfig, CLIPModel, CLIPProcessor
from peft import LoraConfig, get_peft_model, PeftModel

from adstyle.utils.artifacts import sha256, write_json, object_hash

BASE_ID = "openai/clip-vit-base-patch32"


def normalize(values):
    values = values.float()
    if values.ndim != 2 or not torch.isfinite(values).all():
        raise ValueError("invalid embeddings")
    norms = values.norm(dim=-1, keepdim=True)
    if (norms <= 1e-12).any():
        raise ValueError("zero embedding norm")
    return values / norms


@dataclass
class CLIPBundle:
    model: object
    processor: object
    provenance: dict
    adapter_sha256: str | None = None

    def encode_batch(self, images, texts):
        if not texts or len(images) != len(texts):
            raise ValueError("empty/mismatched image-text batch")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("empty caption")
        if self.provenance["is_mock"]:
            tokens = [
                [257, *[b + 1 for b in text.encode("utf-8")], 258] for text in texts
            ]
            truncated = [len(ids) > 77 for ids in tokens]
            tokens = [ids[:76] + [258] if len(ids) > 77 else ids for ids in tokens]
            ids = torch.zeros(len(tokens), 77, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, row in enumerate(tokens):
                ids[i, : len(row)] = torch.tensor(row)
                mask[i, : len(row)] = 1
            pixels = torch.stack(
                [
                    torch.from_numpy(
                        np.array(
                            ImageOps.exif_transpose(image)
                            .convert("RGB")
                            .resize((16, 16)),
                            dtype=np.float32,
                        ).transpose(2, 0, 1)
                        / 127.5
                        - 1
                    )
                    for image in images
                ]
            )
            return {
                "pixel_values": pixels,
                "input_ids": ids,
                "attention_mask": mask,
                "truncated": truncated,
            }
        raw = self.processor.tokenizer(
            texts, truncation=False, add_special_tokens=True
        )["input_ids"]
        values = dict(
            self.processor(
                images=[ImageOps.exif_transpose(im).convert("RGB") for im in images],
                text=texts,
                padding="max_length",
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
        )
        values["truncated"] = [len(ids) > 77 for ids in raw]
        return values

    def encode_images(self, images):
        return self.encode_batch(images, ["image"] * len(images))["pixel_values"]

    def encode_query(self, text):
        encoded = self.encode_batch([Image.new("RGB", (16, 16))], [text])
        if encoded["truncated"][0]:
            raise ValueError("query exceeds 77 tokens; shorten it explicitly")
        device = next(self.model.parameters()).device
        with torch.no_grad():
            return normalize(
                self.model.get_text_features(
                    input_ids=encoded["input_ids"].to(device),
                    attention_mask=encoded["attention_mask"].to(device),
                )
            )

    def embeddings(self, encoded):
        device = next(self.model.parameters()).device
        image = normalize(
            self.model.get_image_features(
                pixel_values=encoded["pixel_values"].to(device)
            )
        )
        with torch.no_grad():
            text = normalize(
                self.model.get_text_features(
                    input_ids=encoded["input_ids"].to(device),
                    attention_mask=encoded["attention_mask"].to(device),
                )
            )
        if image.shape[1] != 512 or text.shape != image.shape:
            raise ValueError("projected embedding dimension mismatch")
        return image, text


def make_mock_bundle(seed=42):
    # Fork RNG so loading the model doesn't silently perturb the caller's training RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        config = CLIPConfig(
            projection_dim=512,
            text_config={
                "vocab_size": 259,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "max_position_embeddings": 77,
                "bos_token_id": 257,
                "eos_token_id": 258,
                "pad_token_id": 0,
            },
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "image_size": 16,
                "patch_size": 8,
            },
        )
        model = CLIPModel(config)
    model.requires_grad_(False)
    return CLIPBundle(
        model,
        None,
        {
            "schema_version": "1.0.0",
            "is_mock": True,
            "base_model_id": "mock/tiny-random-clip",
            "base_model_revision": f"mock-seed-{seed}",
            "processor_revision": "mock-byte-tokenizer-v1",
            "base_seed": seed,
            "preprocessing": {
                "image_size": 16,
                "normalize": "x/127.5-1",
                "tokenizer": "utf8-byte",
                "max_length": 77,
            },
            "base_config_sha256": object_hash(config.to_dict()),
            "base_files_sha256": None,
        },
    )


def load_base(directory, revision):
    directory = Path(directory)
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        raise ValueError("real revision must be a pinned 40-character commit")
    if not directory.is_dir():
        raise ValueError("local CLIP directory missing; download disabled")
    files = {
        p.name: sha256(p)
        for p in sorted(directory.iterdir())
        if p.is_file()
        and (
            p.suffix in (".json", ".txt", ".safetensors", ".bin")
            and p.name != "adstyle_source.json"
        )
    }
    source_path = directory / "adstyle_source.json"
    if not source_path.is_file():
        raise ValueError(
            "local checkpoint requires adstyle_source.json with model_id, revision, files checksums"
        )
    source = json.loads(source_path.read_text())
    if (
        source.get("model_id") != BASE_ID
        or source.get("revision") != revision
        or source.get("files") != files
    ):
        raise ValueError("local checkpoint source/checksum mismatch")
    model = CLIPModel.from_pretrained(str(directory), local_files_only=True)
    config = model.config
    expected = (
        config.projection_dim,
        config.vision_config.hidden_size,
        config.vision_config.patch_size,
        config.vision_config.num_hidden_layers,
        config.text_config.max_position_embeddings,
    )
    if expected != (512, 768, 32, 12, 77):
        raise ValueError("checkpoint architecture is not CLIP ViT-B/32")
    processor = CLIPProcessor.from_pretrained(str(directory), local_files_only=True)
    model.requires_grad_(False)
    return CLIPBundle(
        model,
        processor,
        {
            "schema_version": "1.0.0",
            "is_mock": False,
            "base_model_id": BASE_ID,
            "base_model_revision": revision,
            "processor_revision": revision,
            "preprocessing": processor.image_processor.to_dict(),
            "base_config_sha256": object_hash(
                {k: v for k, v in config.to_dict().items() if k != "_name_or_path"}
            ),
            "base_files_sha256": object_hash(files),
        },
    )


def inject_vision_lora(bundle, rank=4, alpha=8, seed=42):
    if isinstance(bundle.model, PeftModel):
        raise ValueError("adapter already present")
    if type(rank) is not int or rank < 1 or alpha <= 0:
        raise ValueError("invalid LoRA rank/alpha")
    # Inspect actual attention children; never suffix-match q/v across both towers.
    targets = []
    for name, module in bundle.model.named_modules():
        if name.startswith("vision_model.") and name.endswith(".self_attn"):
            for projection in ("q_proj", "v_proj"):
                child = getattr(module, projection, None)
                if not isinstance(child, torch.nn.Linear):
                    raise ValueError(f"LoRA target absent: {name}.{projection}")
                targets.append(name + "." + projection)
    if not targets:
        raise ValueError("no vision attention LoRA targets discovered")
    bundle.model.requires_grad_(False)
    expression = "^(?:" + "|".join(re.escape(name) for name in targets) + ")$"
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=expression,
        lora_dropout=0.0,
        bias="none",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        bundle.model = get_peft_model(bundle.model, config)
    bundle.model.print_trainable_parameters()
    bundle.provenance["lora_targets"] = targets
    bundle.provenance["lora_rank"] = rank
    bundle.provenance["lora_alpha"] = alpha
    bundle.provenance["lora_seed"] = seed
    return audit_trainable(bundle)


def audit_trainable(bundle):
    names = []
    count = 0
    total = 0
    for name, p in bundle.model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            if (
                "vision_model." not in name
                or ".self_attn." not in name
                or ".lora_" not in name
                or not any(f".{q}." in name for q in ("q_proj", "v_proj"))
            ):
                raise ValueError("unexpected trainable parameter: " + name)
            names.append(name)
            count += p.numel()
    if not names:
        raise ValueError("zero trainable LoRA parameters")
    return {"trainable_names": names, "trainable_count": count, "total_count": total}


def save_adapter(bundle, directory):
    if not isinstance(bundle.model, PeftModel):
        raise ValueError("no PEFT adapter to save")
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    bundle.model.save_pretrained(path, safe_serialization=True)
    bundle.adapter_sha256 = sha256(path / "adapter_model.safetensors")
    write_json(
        path / "adstyle_adapter.json",
        {
            "provenance": bundle.provenance,
            "adapter_sha256": bundle.adapter_sha256,
            "adapter_config_sha256": sha256(path / "adapter_config.json"),
        },
    )
    return bundle.adapter_sha256


def load_adapter(bundle, directory, trainable=False):
    path = Path(directory)
    meta = json.loads((path / "adstyle_adapter.json").read_text())
    for key, value in bundle.provenance.items():
        if meta["provenance"].get(key) != value:
            raise ValueError("adapter/base provenance mismatch: " + key)
    if (
        sha256(path / "adapter_model.safetensors") != meta["adapter_sha256"]
        or sha256(path / "adapter_config.json") != meta["adapter_config_sha256"]
    ):
        raise ValueError("adapter checksum mismatch")
    bundle.model = PeftModel.from_pretrained(
        bundle.model, str(path), is_trainable=trainable, local_files_only=True
    )
    bundle.provenance = meta["provenance"]
    bundle.adapter_sha256 = meta["adapter_sha256"]
    if trainable:
        audit_trainable(bundle)
    else:
        bundle.model.eval().requires_grad_(False)
    return bundle
