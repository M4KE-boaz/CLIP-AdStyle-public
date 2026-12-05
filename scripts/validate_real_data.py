#!/usr/bin/env python3
"""Read-only CPU preflight; missing real CLIP tokenizer/splits is BLOCKED, never silently passed."""

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.data.readiness import preflight, local_clip_tokenizer
from adstyle.utils.artifacts import ROOT, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "captions", "report"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--splits", type=Path)
    p.add_argument("--tokenizer-dir", type=Path)
    p.add_argument("--tokenizer-revision")
    p.add_argument("--expected-count", type=int, default=12658)
    p.add_argument("--expected-prompt")
    p.add_argument(
        "--allow-mock",
        action="store_true",
        help="Explicit CPU fixture checks only, never real training readiness",
    )
    a = p.parse_args()
    if a.expected_count < 1:
        p.error("expected-count must be positive")
    if not a.report.resolve().is_relative_to(ROOT) or a.report.exists():
        p.error("report must be a NEW project file; inputs are never overwritten")
    tokenizer = None
    info = None
    if a.tokenizer_dir:
        try:
            tokenizer, info = local_clip_tokenizer(
                a.tokenizer_dir, a.tokenizer_revision
            )
        except (OSError, ValueError, ImportError) as exc:
            info = {"status": "NOT_TESTED", "error": str(exc)}
    report = preflight(
        a.manifest,
        a.captions,
        splits=a.splits,
        allow_mock=a.allow_mock,
        expected_count=a.expected_count,
        tokenizer=tokenizer,
        tokenizer_info=info,
        expected_prompt=a.expected_prompt,
    )
    a.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.report, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "errors": len(report["errors"]),
                "blockers": report["blockers"],
                "report": str(a.report),
            },
            indent=2,
        )
    )
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
