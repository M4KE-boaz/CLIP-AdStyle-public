"""Bounded CPU-mock / approved CUDA pilot training with resumable optimizer steps."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import numpy as np
import torch
import transformers
import peft
from .dataset import make_loader
from .losses import contrastive_loss, ambiguous_pairs
from .model import audit_trainable, save_adapter
from adstyle.utils.artifacts import ROOT, object_hash, write_json, sha256


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 3
    max_steps: int = 100
    batch_size: int = 8
    gradient_accumulation: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    temperature: float = 0.07
    max_grad_norm: float = 1.0
    precision: str = "fp32"
    device: str = "cpu"
    patience: int = 2
    min_delta: float = 0.0
    loss_mode: str = "baseline"
    gpu_approved: bool = False
    # Real-data row cap. Default keeps the 1.5K–3K pilot gate; raise only explicitly.
    max_train_rows: int = 3000

    def validate(self, is_mock, n):
        if any(
            type(x) is not int or x < 1
            for x in (
                self.epochs,
                self.max_steps,
                self.gradient_accumulation,
                self.patience,
            )
        ):
            raise ValueError(
                "epochs/steps/accumulation/patience must be positive integers"
            )
        if self.batch_size < 2 or n < self.batch_size:
            raise ValueError(
                "contrastive batch requires >=2 examples, and at least one full batch"
            )
        if not all(
            np.isfinite(x)
            for x in (
                self.learning_rate,
                self.weight_decay,
                self.temperature,
                self.max_grad_norm,
                self.min_delta,
            )
        ):
            raise ValueError("nonfinite optimizer config")
        if (
            self.learning_rate <= 0
            or self.weight_decay < 0
            or self.max_grad_norm <= 0
            or self.min_delta < 0
            or not 0 < self.temperature < 100
        ):
            raise ValueError("invalid optimizer config")
        if self.loss_mode not in ("baseline", "mask_ambiguous", "multi_positive"):
            raise ValueError("invalid loss mode")
        if self.device not in ("cpu", "cuda"):
            raise ValueError(
                "MPS training is NOT_TESTED and disabled; use CPU mock or approved NVIDIA CUDA"
            )
        if is_mock and (self.device != "cpu" or self.precision != "fp32"):
            raise ValueError("mock smoke is CPU fp32 only")
        if type(self.max_train_rows) is not int or self.max_train_rows < 1500:
            raise ValueError("max_train_rows must be an integer >= 1500")
        if not is_mock and (
            not self.gpu_approved
            or self.device != "cuda"
            or not 1500 <= n <= self.max_train_rows
        ):
            raise ValueError(
                "real training requires prior GPU approval, CUDA and "
                f"1500–{self.max_train_rows} valid training pairs (max_train_rows)"
            )
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("unsupported precision")
        if self.device == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA unavailable; no CPU/MPS fallback")
            if self.precision == "bf16" and not torch.cuda.is_bf16_supported():
                raise ValueError("bf16 unsupported by this GPU")


def relations_for(items, config, relations):
    captions = [r["style_caption_en"] for r in items]
    groups = [r["duplicate_group_id"] for r in items]
    styles = [relations.get(r["image_id"]) for r in items]
    ambiguous = ambiguous_pairs(captions, groups, styles)
    if config.loss_mode == "baseline":
        return {}, int(ambiguous.sum().item())
    if config.loss_mode == "mask_ambiguous":
        return {"ambiguous": ambiguous}, int(ambiguous.sum().item())
    if not relations:
        raise ValueError(
            "multi_positive requires explicit human-reviewed relations; captions are not ground truth"
        )
    positives = torch.eye(len(items), dtype=torch.bool)
    for i in range(len(items)):
        for j in range(len(items)):
            if styles[i] is not None and styles[i] == styles[j]:
                positives[i, j] = True
    return {"positives": positives, "ambiguous": ambiguous & ~positives}, int(
        ambiguous.sum().item()
    )


def load_relations(path, dataset):
    """Optional reviewed style groups; near-caption similarity is never auto truth."""
    if path is None:
        return {}
    from adstyle.utils.artifacts import read_jsonl

    rows = read_jsonl(path, "image_id")
    allowed = {r["image_id"] for r in dataset.rows}
    for row in rows:
        if (
            row["image_id"] not in allowed
            or row.get("human_reviewed") is not True
            or not isinstance(row.get("style_group"), str)
            or not row["style_group"].strip()
            or not isinstance(row.get("evidence"), str)
            or not row["evidence"].strip()
        ):
            raise ValueError(
                "style relation requires known ID, human_reviewed, style_group and evidence"
            )
    return {r["image_id"]: r["style_group"] for r in rows}


def train(bundle, train_data, val_data, output, config, *, resume=None, relations=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    relations = relations or {}
    config.validate(train_data.is_mock, len(train_data))
    if train_data.split != "train" or val_data.split != "val" or len(val_data) < 2:
        raise ValueError("train and >=2-example validation splits required")
    if (
        bundle.provenance["is_mock"] != train_data.is_mock
        or val_data.is_mock != train_data.is_mock
        or train_data.provenance["all_splits_sha256"]
        != val_data.provenance["all_splits_sha256"]
    ):
        raise ValueError("training provenance mismatch")
    if config.loss_mode == "multi_positive" and not relations:
        raise ValueError("multi_positive requires reviewed relations")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    if config.device == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.reset_peak_memory_stats()
    audit = audit_trainable(bundle)
    bundle.model.to(config.device)
    params = [p for p in bundle.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=config.device == "cuda" and config.precision == "fp16"
    )
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
        config.precision
    ]

    def amp():
        return (
            torch.autocast("cuda", dtype=dtype)
            if config.device == "cuda" and config.precision != "fp32"
            else nullcontext()
        )

    run = Path(output)
    run.mkdir(parents=True, exist_ok=False)
    training_identity = {
        "data": train_data.provenance,
        "image_ids": [r["image_id"] for r in train_data.rows],
        "duplicate_groups": sorted({r["duplicate_group_id"] for r in train_data.rows}),
        "image_sha256": sorted({r["sha256"] for r in train_data.rows}),
    }
    if (
        "training_identity" in bundle.provenance
        and bundle.provenance["training_identity"] != training_identity
    ):
        raise ValueError("adapter training data provenance mismatch")
    bundle.provenance["training_identity"] = training_identity
    invariants = {
        k: v
        for k, v in asdict(config).items()
        if k not in ("epochs", "max_steps", "gpu_approved", "max_train_rows")
    }
    contract = {
        "config": invariants,
        "data": train_data.provenance,
        "model": bundle.provenance,
        "relations_sha256": object_hash(relations),
    }
    step = 0
    start_epoch = 0
    start_batch = 0
    best = float("inf")
    bad_epochs = 0
    latest = None
    if resume:
        prior = Path(resume)
        meta = json.loads((prior / "checkpoint.json").read_text())
        if meta.get("schema_version") != "1.0.0":
            raise ValueError("unsupported checkpoint version")
        if meta["contract"] != contract:
            raise ValueError("resume config/data/model mismatch")
        if sha256(prior / "state.pt") != meta["state_sha256"]:
            raise ValueError("checkpoint state checksum mismatch")
        if bundle.adapter_sha256 != meta["adapter_sha256"]:
            raise ValueError("resume requires matching checkpoint adapter")
        state = torch.load(prior / "state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        if config.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        step = meta["global_step"]
        start_epoch = meta["epoch"]
        start_batch = meta["next_batch"]
        best = meta["best_val_loss"]
        bad_epochs = meta["bad_epochs"]
        if best is None:
            best = float("inf")
        if step >= config.max_steps:
            raise ValueError("resume max_steps must exceed completed steps")
        if start_epoch >= config.epochs:
            raise ValueError("resume epochs must exceed completed epochs")
        if bad_epochs >= config.patience:
            raise ValueError("checkpoint already reached early stop")
    started = time.perf_counter()
    environment = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": config.device,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if config.device == "cuda" else None,
    }
    report = {
        "schema_version": "1.0.0",
        "status": "CPU_MOCK" if train_data.is_mock else "REAL",
        "is_mock": train_data.is_mock,
        "config": asdict(config),
        "optimizer": "AdamW, trainable vision LoRA only",
        "audit": audit,
        "contract": contract,
        "environment": environment,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "peak_vram_bytes": None,
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "code_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
        ),
        "data_rows": {"train": len(train_data), "val": len(val_data)},
        "dropped_train_rows_per_epoch": len(train_data) % config.batch_size,
        "note": "Gradient accumulation does not enlarge the in-batch contrastive negative pool.",
        "cost_usd": 0 if train_data.is_mock else None,
        "resume": str(resume) if resume else None,
        "source_command": sys.argv,
    }
    write_json(run / "run.json", report)

    def log(row):
        with (run / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def checkpoint(epoch, next_batch):
        nonlocal latest
        latest = run / f"checkpoint-{step:06d}"
        latest.mkdir()
        digest = save_adapter(bundle, latest / "adapter")
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all() if config.device == "cuda" else []
                ),
            },
            latest / "state.pt",
        )
        write_json(
            latest / "checkpoint.json",
            {
                "schema_version": "1.0.0",
                "contract": contract,
                "global_step": step,
                "epoch": epoch,
                "next_batch": next_batch,
                "best_val_loss": best if np.isfinite(best) else None,
                "bad_epochs": bad_epochs,
                "adapter_sha256": digest,
                "state_sha256": sha256(latest / "state.pt"),
            },
        )

    try:
        for epoch in range(start_epoch, config.epochs):
            generator = torch.Generator().manual_seed(config.seed + epoch)
            loader = make_loader(
                train_data,
                config.batch_size,
                shuffle=True,
                generator=generator,
                drop_last=True,
            )
            iterator = iter(loader)
            offset = start_batch if epoch == start_epoch else 0
            for _ in range(offset):
                next(iterator)
            bundle.model.train()
            bundle.model.get_base_model().text_model.eval()
            while offset < len(loader):
                count = min(config.gradient_accumulation, len(loader) - offset)
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.0
                truncated = 0
                ambiguous_count = 0
                for _ in range(count):
                    items = next(iterator)
                    encoded = bundle.encode_batch(
                        [r["image"] for r in items],
                        [r["style_caption_en"] for r in items],
                    )
                    truncated += sum(encoded["truncated"])
                    relations_args, amb = relations_for(items, config, relations)
                    ambiguous_count += amb
                    with amp():
                        image, text = bundle.embeddings(encoded)
                    # float32 contrastive reduction even under mixed precision.
                    with torch.autocast(config.device, enabled=False):
                        loss = contrastive_loss(
                            image.float(),
                            text.float(),
                            config.temperature,
                            **relations_args,
                        )
                    scaler.scale(loss / count).backward()
                    loss_sum += float(loss.detach())
                scaler.unscale_(optimizer)
                gradients = {
                    name: float(p.grad.float().norm())
                    for name, p in bundle.model.named_parameters()
                    if p.requires_grad and p.grad is not None
                }
                if set(gradients) != set(audit["trainable_names"]) or not all(
                    np.isfinite(v) for v in gradients.values()
                ):
                    raise ValueError("missing/nonfinite LoRA gradient")
                if any(
                    p.grad is not None
                    for p in bundle.model.parameters()
                    if not p.requires_grad
                ):
                    raise ValueError("frozen base received gradient")
                torch.nn.utils.clip_grad_norm_(
                    params, config.max_grad_norm, error_if_nonfinite=True
                )
                scaler.step(optimizer)
                scaler.update()
                step += 1
                offset += count
                log(
                    {
                        "event": "optimizer_step",
                        "step": step,
                        "epoch": epoch,
                        "next_batch": offset,
                        "loss": loss_sum / count,
                        "caption_truncations": truncated,
                        "ambiguous_directed_pairs": ambiguous_count,
                        "gradient_norms": gradients,
                    }
                )
                # Every optimizer boundary is resumable. Keep runs bounded with max_steps.
                checkpoint(epoch, offset)
                if step >= config.max_steps:
                    break
            bundle.model.eval()
            val_losses = []
            val_truncations = 0
            with torch.no_grad():
                for items in make_loader(
                    val_data,
                    min(config.batch_size, len(val_data)),
                    generator=torch.Generator().manual_seed(
                        config.seed + 100000 + epoch
                    ),
                ):
                    if len(items) < 2:
                        continue
                    encoded = bundle.encode_batch(
                        [r["image"] for r in items],
                        [r["style_caption_en"] for r in items],
                    )
                    val_truncations += sum(encoded["truncated"])
                    with amp():
                        image, text = bundle.embeddings(encoded)
                    val_losses.append(
                        float(contrastive_loss(image, text, config.temperature))
                    )
            value = float(np.mean(val_losses))
            epoch_complete = offset == len(loader)
            if epoch_complete and value < best - config.min_delta:
                best = value
                bad_epochs = 0
                write_json(
                    run / "best_checkpoint.json",
                    {"checkpoint": str(latest), "val_loss": value},
                )
            elif epoch_complete:
                bad_epochs += 1
            log(
                {
                    "event": "validation",
                    "epoch": epoch,
                    "step": step,
                    "loss": value,
                    "objective": "baseline symmetric InfoNCE",
                    "caption_truncations": val_truncations,
                    "epoch_complete": epoch_complete,
                    "early_stop_updated": epoch_complete,
                }
            )
            # Update the latest boundary state after validation, preserving optimizer/RNG.
            meta = json.loads((latest / "checkpoint.json").read_text())
            meta.update(
                best_val_loss=best if np.isfinite(best) else None, bad_epochs=bad_epochs
            )
            if offset == len(loader):
                meta.update(epoch=epoch + 1, next_batch=0)
            write_json(latest / "checkpoint.json", meta)
            if step >= config.max_steps or bad_epochs >= config.patience:
                break
        report.update(
            global_step=step,
            latest_checkpoint=str(latest),
            best_val_loss=best if np.isfinite(best) else None,
            elapsed_seconds=time.perf_counter() - started,
            peak_vram_bytes=(
                torch.cuda.max_memory_allocated() if config.device == "cuda" else None
            ),
        )
        write_json(run / "run.json", report)
        return report
    except Exception as exc:
        report.update(
            status="FAILED",
            error=f"{type(exc).__name__}: {exc}",
            elapsed_seconds=time.perf_counter() - started,
            peak_vram_bytes=(
                torch.cuda.max_memory_allocated() if config.device == "cuda" else None
            ),
            oom_advice="Lower microbatch size; increase accumulation. No automatic retry or CPU fallback.",
        )
        write_json(run / "run.json", report)
        raise
