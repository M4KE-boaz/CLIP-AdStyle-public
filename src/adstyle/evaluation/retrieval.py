"""Fixed-pool human relevance metrics. Unjudged is never silently a human zero."""

from collections import defaultdict
import math
import numpy as np
from adstyle.search.retrieve import MODEL_KEYS, SORTING
from adstyle.utils.artifacts import object_hash


def validate_queries(rows, allow_mock=False):
    ids = set()
    texts = set()
    if not rows:
        raise ValueError("empty query set")
    for row in rows:
        if (
            row.get("schema_version") != "1.0.0"
            or type(row.get("is_mock")) is not bool
            or type(row.get("category_cross")) is not bool
            or any(
                not isinstance(row.get(k), str) or not row[k].strip()
                for k in ("query_id", "text_en", "author_id", "query_version")
            )
        ):
            raise ValueError("invalid query contract")
        if row["source"] != ("synthetic" if row["is_mock"] else "human"):
            raise ValueError("query source mismatch")
        if row["is_mock"] and not allow_mock:
            raise ValueError("synthetic queries require allow_mock")
        text = " ".join(row["text_en"].lower().split())
        if row["query_id"] in ids or text in texts:
            raise ValueError("duplicate query ID/text")
        ids.add(row["query_id"])
        texts.add(text)
    return ids


def resolve_labels(rows, query_ids, image_ids, allow_mock=False):
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        if (
            row.get("schema_version") != "1.0.0"
            or type(row.get("is_mock")) is not bool
            or any(
                not isinstance(row.get(k), str) or not row[k].strip()
                for k in ("query_id", "image_id", "annotator_id", "label_version")
            )
            or not isinstance(row.get("notes"), str)
        ):
            raise ValueError("invalid label contract")
        if row["is_mock"] and not allow_mock:
            raise ValueError("mock relevance labels prohibited")
        if row["query_id"] not in query_ids or row["image_id"] not in image_ids:
            raise ValueError("unknown label query/image")
        grade = row.get("grade")
        if grade is not None and (type(grade) is not int or grade not in (0, 1, 2)):
            raise ValueError("grade must be 0/1/2/null")
        key = (row["query_id"], row["image_id"], row["annotator_id"])
        if key in seen:
            raise ValueError("duplicate rating")
        seen.add(key)
        groups[key[:2]].append(row)
    result = {q: {} for q in query_ids}
    for (qid, iid), ratings in groups.items():
        final = [
            r["grade"]
            for r in ratings
            if r["annotator_id"] == "adjudicated" and r["grade"] is not None
        ]
        grades = {r["grade"] for r in ratings if r["grade"] is not None}
        if not final and len(grades) > 1:
            raise ValueError("disagreement requires explicit adjudicated rating")
        result[qid][iid] = final[0] if final else next(iter(grades), None)
    return result


def ranking_metrics(ranking, grades):
    if len(set(ranking)) != len(ranking):
        raise ValueError("duplicate ranking image")
    if any(
        g is not None and (type(g) is not int or g not in (0, 1, 2))
        for g in grades.values()
    ):
        raise ValueError("invalid relevance grade")
    top = ranking[:5]
    values = [grades.get(i) for i in top]
    dcg = sum(
        (2 ** (g or 0) - 1) / math.log2(rank + 2) for rank, g in enumerate(values)
    )
    ideal = sorted((g for g in grades.values() if g is not None), reverse=True)[:5]
    idcg = sum((2**g - 1) / math.log2(rank + 2) for rank, g in enumerate(ideal))
    return {
        "p_at_5": sum(g is not None and g >= 1 for g in values) / 5,
        "ndcg_at_5": dcg / idcg if idcg else None,
        "judged_coverage_at_5": sum(g is not None for g in values) / 5,
        "unjudged_returned_at_5": sum(g is None for g in values),
        "returned_at_5": len(top),
    }


def validate_comparison(base, lora, queries, allow_mock=False):
    qids = validate_queries(queries, allow_mock)
    for run in (base, lora):
        if run.get("schema_version") != "1.0.0" or run.get(
            "queries_sha256"
        ) != object_hash(queries):
            raise ValueError("query/version mismatch")
        meta = run["index_meta"]
        if meta.get("gallery_role") != "evaluation" or meta.get(
            "gallery_split"
        ) not in ("test", "val"):
            raise ValueError("held-out gallery required")
        if meta.get("sorting") != SORTING:
            raise ValueError("sorting mismatch")
        if meta.get("is_mock") and not allow_mock:
            raise ValueError("mock index prohibited")
        ids = run["image_ids"]
        if len(set(ids)) != len(ids) or set(run["rankings"]) != qids:
            raise ValueError("ranking IDs mismatch")
        for ranking in run["rankings"].values():
            seen = set()
            for rank, row in enumerate(ranking, 1):
                if (
                    row["image_id"] not in ids
                    or row["image_id"] in seen
                    or row.get("rank") != rank
                    or not math.isfinite(row["score"])
                ):
                    raise ValueError("invalid ranking")
                seen.add(row["image_id"])
            if ranking != sorted(ranking, key=lambda r: (-r["score"], r["image_id"])):
                raise ValueError("ranking sorting mismatch")
    keys = (
        *MODEL_KEYS,
        "manifest_sha256",
        "captions_sha256",
        "split_sha256",
        "all_splits_sha256",
        "image_ids_sha256",
        "metadata_sha256",
        "gallery_role",
        "gallery_split",
        "sorting",
        "is_mock",
    )
    if (
        any(base["index_meta"].get(k) != lora["index_meta"].get(k) for k in keys)
        or base["image_ids"] != lora["image_ids"]
    ):
        raise ValueError("unfair baseline/LoRA gallery/model/preprocessing comparison")
    if (
        base["index_meta"]["adapter_sha256"] is not None
        or not lora["index_meta"]["adapter_sha256"]
    ):
        raise ValueError("base/LoRA adapter roles invalid")
    if any(q["is_mock"] != base["index_meta"]["is_mock"] for q in queries):
        raise ValueError("query/index mock mismatch")
    return qids


def evaluate_pair(
    base, lora, queries, labels, *, allow_mock=False, bootstrap=2000, seed=42
):
    qids = validate_comparison(base, lora, queries, allow_mock)
    if any(r.get("is_mock") != base["index_meta"]["is_mock"] for r in labels):
        raise ValueError("label/index mock mismatch")
    judged = resolve_labels(labels, qids, set(base["image_ids"]), allow_mock)
    is_mock = base["index_meta"]["is_mock"]
    report = {
        "schema_version": "1.0.0",
        "is_mock": is_mock,
        "status": "CPU_MOCK" if is_mock else "REAL",
        "queries_sha256": object_hash(queries),
        "labels_sha256": object_hash(labels),
        "index_meta": {"base": base["index_meta"], "lora": lora["index_meta"]},
        "policy": {
            "relevant_grade": 1,
            "denominator": 5,
            "gain": "2**grade-1",
            "discount": "log2(rank+1)",
            "idcg": "fixed judged pool only",
            "unjudged": "zero contribution; coverage reported",
            "zero_idcg": "null, excluded from nDCG macro",
        },
        "limitations": [
            "Incomplete pooled judgments are not exhaustive gallery relevance.",
            "Product category similarity alone is not style relevance.",
        ],
        "real_training_status": "NOT_RUN" if is_mock else "EXTERNAL_CHECKPOINT",
        "metrics": None,
        "per_query": [],
        "bootstrap": None,
    }
    eligible = [
        q for q in queries if any(v is not None for v in judged[q["query_id"]].values())
    ]
    report["unlabeled_query_count"] = len(queries) - len(eligible)
    if not eligible:
        report["status"] = "BLOCKED"
        report["reason"] = "No relevance labels; human metrics not measured."
        return report
    for q in eligible:
        qid = q["query_id"]
        report["per_query"].append(
            {
                "query_id": qid,
                "category_cross": q["category_cross"],
                **{
                    name: ranking_metrics(
                        [r["image_id"] for r in run["rankings"][qid]], judged[qid]
                    )
                    for name, run in [("base", base), ("lora", lora)]
                },
            }
        )

    def macro(rows):
        output = {}
        for name in ("base", "lora"):
            output[name] = {}
            for key in ("p_at_5", "ndcg_at_5", "judged_coverage_at_5"):
                values = [r[name][key] for r in rows if r[name][key] is not None]
                output[name][key] = float(np.mean(values)) if values else None
            output[name]["zero_idcg_queries"] = sum(
                r[name]["ndcg_at_5"] is None for r in rows
            )
        return output

    report["metrics"] = macro(report["per_query"])
    cross = [r for r in report["per_query"] if r["category_cross"]]
    report["category_cross"] = {
        "query_count": len(cross),
        "metrics": macro(cross) if cross else None,
        "note": "Human review must check style across different product categories.",
    }
    report["bootstrap"] = {
        "seed": seed,
        "iterations": bootstrap,
        "method": "paired query resampling percentile 95%",
        "delta_lora_minus_base": {},
    }
    rng = np.random.default_rng(seed)
    for key in ("p_at_5", "ndcg_at_5"):
        values = np.array(
            [
                r["lora"][key] - r["base"][key]
                for r in report["per_query"]
                if r["base"][key] is not None and r["lora"][key] is not None
            ]
        )
        ci = None
        if len(values) >= 2 and bootstrap > 0:
            means = np.array(
                [
                    rng.choice(values, len(values), replace=True).mean()
                    for _ in range(bootstrap)
                ]
            )
            ci = np.quantile(means, [0.025, 0.975]).tolist()
        report["bootstrap"]["delta_lora_minus_base"][key] = {
            "n_queries": len(values),
            "ci_95": ci,
        }
    return report
