#!/usr/bin/env python3
"""CPU synthetic smoke or explicitly approved NVIDIA pilot; no downloads."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.clip.cli import model_arguments, data_arguments, get_bundle, get_dataset
from adstyle.clip.model import inject_vision_lora
from adstyle.clip.trainer import TrainConfig, train, load_relations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model_arguments(p)
    data_arguments(p)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument(
        "--gpu-approved",
        action="store_true",
        help="Records prior user authorization; does not itself grant approval",
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gradient-accumulation", type=int, default=1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--alpha", type=int, default=8)
    p.add_argument(
        "--loss-mode",
        choices=["baseline", "mask_ambiguous", "multi_positive"],
        default="baseline",
    )
    p.add_argument("--style-relations", type=Path)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data/config only; no model loading/training",
    )
    p.add_argument(
        "--max-train-rows",
        type=int,
        default=3000,
        help="Real-data row cap (default 3000 = pilot gate). Raise explicitly for full-train runs",
    )
    p.add_argument(
        "--train-limit",
        type=int,
        help="Select whole train groups up to this row limit for a 1.5K–3K pilot; never changes val/test",
    )
    args = p.parse_args()
    if args.adapter and not args.resume:
        p.error("training adapter requires --resume checkpoint")
    if args.resume:
        if args.adapter:
            p.error("--resume determines adapter automatically")
        args.adapter = args.resume / "adapter"
    config = TrainConfig(
        **{key: getattr(args, key) for key in TrainConfig.__dataclass_fields__}
    )
    train_data = get_dataset(args, "train")
    val_data = get_dataset(args, "val")
    if args.train_limit is not None:
        train_data.limit_train(args.train_limit, args.seed)
    config.validate(train_data.is_mock, len(train_data))
    relations = load_relations(args.style_relations, train_data)
    if args.dry_run:
        print(
            {
                "status": "NOT_RUN",
                "valid_train_rows": len(train_data),
                "val_rows": len(val_data),
                "config": vars(config),
            }
        )
        return
    bundle = get_bundle(args, trainable=True)
    if not args.resume:
        inject_vision_lora(bundle, args.rank, args.alpha, args.seed)
    report = train(
        bundle,
        train_data,
        val_data,
        args.output,
        config,
        resume=args.resume,
        relations=relations,
    )
    print(
        {
            "status": report["status"],
            "steps": report["global_step"],
            "checkpoint": report["latest_checkpoint"],
        }
    )


if __name__ == "__main__":
    main()
