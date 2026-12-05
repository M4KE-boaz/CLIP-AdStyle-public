#!/usr/bin/env python3
"""Score blind A/B judgments from make_preference_sheet.py (EVALUATION.md 1-4).

Model names come from provenance ("models": first/second; older sheets: base/lora).
Per annotator: second wins / first wins / ties, win rate = second / (second + first).
Per query (aggregate over annotators): the model with more votes wins, otherwise tie. Ties are excluded from the win rate and reported.
Significance: exact two-sided sign test (binomial p=0.5) on aggregated query outcomes.

Example:
  .venv/bin/python scripts/score_preference.py \
    --provenance results/human-eval/preference-sheet/provenance.json \
    --judgments results/human-eval/judgments-minseo.csv \
    --output results/experiments/retrieval-human/preference.json
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(outcomes, first, second):
    w2 = sum(o == second for o in outcomes)
    w1 = sum(o == first for o in outcomes)
    tie = sum(o == "tie" for o in outcomes)
    decided = w1 + w2
    return {f"{second}_wins": w2, f"{first}_wins": w1, "ties": tie, "decided": decided,
            "win_rate_of": second, "win_rate": w2 / decided if decided else None,
            "sign_test_p_two_sided": sign_test(w2, w1)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provenance", type=Path, required=True)
    p.add_argument("--judgments", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    prov = json.loads(args.provenance.read_text())
    mapping = prov["mapping"]
    models = prov.get("models", {"first": "base", "second": "lora"})
    first, second = models["first"], models["second"]
    votes = {qid: {} for qid in mapping}  # qid -> annotator -> model name / tie
    for path in args.judgments:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                choice = (row.get("choice") or "").strip().upper()
                annotator = (row.get("annotator_id") or "").strip()
                if not choice:
                    continue  # unjudged, not a tie
                if row.get("sheet_id") != prov["sheet_id"]:
                    raise ValueError(f"{path}: sheet_id {row.get('sheet_id')} != provenance {prov['sheet_id']}")
                qid = row["query_id"]
                if qid not in mapping:
                    raise ValueError(f"{path}: unknown query_id {qid}")
                if choice not in ("A", "B", "S"):
                    raise ValueError(f"{path}: {qid} choice must be A/B/S, got {choice!r}")
                if not annotator:
                    raise ValueError(f"{path}: {qid} has a choice but no annotator_id")
                if annotator in votes[qid]:
                    raise ValueError(f"duplicate judgment: {qid} by {annotator}")
                votes[qid][annotator] = "tie" if choice == "S" else mapping[qid][choice]

    annotators = sorted({a for v in votes.values() for a in v})
    if not annotators:
        raise SystemExit("no judgments found (BLOCKED)")
    per_annotator = {a: summarize([v[a] for v in votes.values() if a in v], first, second) for a in annotators}

    per_query, outcomes, cross_outcomes = [], [], []
    unanimous = multi = 0
    for qid, v in votes.items():
        if not v:
            continue
        n2, n1 = sum(x == second for x in v.values()), sum(x == first for x in v.values())
        outcome = second if n2 > n1 else first if n1 > n2 else "tie"
        outcomes.append(outcome)
        if prov["category_cross"].get(qid):
            cross_outcomes.append(outcome)
        if len(v) >= 2:
            multi += 1
            unanimous += len(set(v.values())) == 1
        per_query.append({"query_id": qid, "votes": v, "outcome": outcome,
                          "identical_top_k": mapping[qid].get("identical_top_k"),
                          "overlap_images": mapping[qid].get("overlap_images")})

    report = {
        "schema_version": "1.0.0",
        "status": "CPU_MOCK" if prov.get("is_mock") else "REAL",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sheet_id": prov["sheet_id"],
        "index": prov["index"],
        "inputs_sha256": prov["inputs_sha256"],
        "annotators": annotators,
        "judged_queries": len(outcomes),
        "unjudged_queries": len(mapping) - len(outcomes),
        "identical_top_k_queries": sum(m.get("identical_top_k", False) for m in mapping.values()),
        "models": models,
        "aggregate": summarize(outcomes, first, second),
        "category_cross": summarize(cross_outcomes, first, second),
        "per_annotator": per_annotator,
        "agreement": {"queries_with_2plus_annotators": multi,
                      "unanimous_fraction": unanimous / multi if multi else None},
        "policy": "query outcome = model with more votes (else tie); ties excluded from win rate; exact two-sided sign test",
        "per_query": per_query,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    agg = report["aggregate"]
    print(f"status={report['status']} judged={len(outcomes)} {second} {agg[second + '_wins']} : "
          f"{first} {agg[first + '_wins']} (ties {agg['ties']}) {second} win_rate={agg['win_rate']} "
          f"p={agg['sign_test_p_two_sided']}")


if __name__ == "__main__":
    main()
