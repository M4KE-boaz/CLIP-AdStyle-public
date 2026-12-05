"""Shared explicit model/data CLI options; every model load is local-only."""

from pathlib import Path
from .dataset import StyleDataset
from .model import load_base, make_mock_bundle, load_adapter


def model_arguments(parser):
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Tiny random CLIP, no pretrained downloads or real performance claims",
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--revision",
        help="Pinned openai/clip-vit-base-patch32 commit, verified in local source manifest",
    )
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--seed", type=int, default=42)


def data_arguments(parser):
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument(
        "--splits",
        type=Path,
        required=True,
        help="Directory containing train/val/test.jsonl",
    )


def get_bundle(args, trainable=False):
    if args.mock:
        if args.model_dir or args.revision:
            raise ValueError("--mock cannot be combined with real model source")
        bundle = make_mock_bundle(args.seed)
    else:
        if not args.model_dir or not args.revision:
            raise ValueError(
                "local --model-dir and --revision required; downloads disabled"
            )
        bundle = load_base(args.model_dir, args.revision)
    if args.adapter:
        load_adapter(bundle, args.adapter, trainable=trainable)
    return bundle


def get_dataset(args, split):
    return StyleDataset(
        args.manifest, args.captions, args.splits, split, allow_mock=args.mock
    )
