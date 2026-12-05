#!/usr/bin/env python3
"""Blind pairwise Top-5 sheet for two search models (EVALUATION.md 1-4).

Inputs are two `search_styles.py --queries` outputs: --base-results (first model) and
--lora-results (second model). Default names are base / lora. For two LoRA versions
(e.g. 40k vs 60k) pass both result files and --names lora-40k lora-60k; the second name is
the one whose win rate is reported. For every query the Base and LoRA
Top-5 are put on side A (left) or B (right) at random (seeded), and the query order is
shuffled. Model identity, rank numbers and scores are hidden. The A/B mapping is written
only to provenance.json — do not open it until judging is finished.

Output directory (new):
  sheet.html          open in a browser, judge, press "CSV 내보내기"
  judgments.csv       same judgments as a spreadsheet (alternative to the HTML)
  images/             thumbnails, so the folder can be zipped and sent to another rater
  provenance.json     hidden A/B mapping + input hashes (needed by score_preference.py)

Example (repo root):
  .venv/bin/python scripts/make_preference_sheet.py \
    --queries results/human-eval/queries/queries.filled.jsonl \
    --base-results results/human-eval/base-results.json \
    --lora-results results/human-eval/lora-results.json \
    --output results/human-eval/preference-sheet
  # LoRA vs LoRA:
  ... --base-results results/human-eval/lora40k-results.json \
      --lora-results results/human-eval/lora60k-results.json --names lora-40k lora-60k \
      --output results/human-eval/sheet-40k-vs-60k
"""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import random
import sys
import uuid

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]  # scripts/eval/<this>
sys.path.insert(0, str(ROOT / "src"))
from adstyle.evaluation.retrieval import validate_comparison, validate_queries  # noqa: E402
from adstyle.search.retrieve import MODEL_KEYS, SORTING  # noqa: E402
from adstyle.utils.artifacts import object_hash  # noqa: E402
from adstyle.utils.artifacts import read_jsonl, safe_image_path  # noqa: E402


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


GALLERY_KEYS = (*MODEL_KEYS, "image_ids_sha256", "metadata_sha256", "gallery_role", "gallery_split",
                "sorting", "is_mock")
SOURCE_KEYS = ("manifest_sha256", "captions_sha256", "split_sha256", "all_splits_sha256")


def validate_relaxed(first, second, queries, allow_mock, need_two_adapters):
    """Fairness on the gallery itself: identical image ids + metadata file + base model/preprocessing.
    Manifest/caption/split file hashes may differ when indexes were built from different training
    datasets that share the same held-out test gallery; those differences are returned and recorded."""
    qids = validate_queries(queries, allow_mock)
    for run in (first, second):
        meta = run["index_meta"]
        if run.get("queries_sha256") != object_hash(queries):
            raise ValueError("query/version mismatch")
        if meta.get("gallery_role") != "evaluation" or meta.get("gallery_split") not in ("test", "val"):
            # Server indexes (indexes/versions/*-test) were embedded with the demo role, so the split
            # label is missing. run_extra.sh only reaches this point after check_gallery_split.py PASS
            # (gallery == test split file, no overlap with the adapters' train split).
            print(f"NOTE: index labelled gallery_role={meta.get('gallery_role')} "
                  f"gallery_split={meta.get('gallery_split')} rows={len(run['image_ids'])}; "
                  "held-out test split verified separately by check_gallery_split.py (gallery_check.json)")
        if meta.get("sorting") != SORTING or set(run["rankings"]) != qids:
            raise ValueError("ranking/sorting mismatch")
        if meta.get("is_mock") and not allow_mock:
            raise ValueError("mock index prohibited")
    if need_two_adapters and not (first["index_meta"].get("adapter_sha256") and second["index_meta"].get("adapter_sha256")):
        raise ValueError("LoRA-vs-LoRA mode needs adapters on both runs")
    if not need_two_adapters and (first["index_meta"].get("adapter_sha256") is not None
                                  or not second["index_meta"].get("adapter_sha256")):
        raise ValueError("base run must have no adapter and the second run must have one")
    bad = [k for k in GALLERY_KEYS if first["index_meta"].get(k) != second["index_meta"].get(k)]
    if bad or first["image_ids"] != second["image_ids"]:
        raise ValueError(f"unfair comparison: gallery/model/preprocessing differ ({bad or 'image_ids'})")
    if first["index_meta"]["adapter_sha256"] == second["index_meta"]["adapter_sha256"]:
        raise ValueError("both runs use the same adapter")
    return [k for k in SOURCE_KEYS if first["index_meta"].get(k) != second["index_meta"].get(k)]


def thumb(image_path, out_dir, size, root):
    src = safe_image_path(image_path, root)
    name = hashlib.sha256(image_path.encode()).hexdigest()[:16] + ".jpg"
    dest = out_dir / name
    if not dest.exists():
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size, size))
            im.save(dest, quality=88)
    return "images/" + name


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>스타일 검색 블라인드 비교</title>
<style>
body{{font-family:system-ui,-apple-system,"Apple SD Gothic Neo",sans-serif;margin:0;background:#f6f5fb;color:#1d1b26}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:12px 24px;display:flex;gap:16px;align-items:center;z-index:2;flex-wrap:wrap}}
header input{{padding:6px 8px;font-size:14px}} button{{padding:8px 14px;font-size:14px;cursor:pointer}}
.guide{{max-width:1200px;margin:16px auto;padding:0 24px;font-size:14px;line-height:1.6}}
.card{{background:#fff;max-width:1200px;margin:16px auto;padding:16px 24px;border-radius:10px;box-shadow:0 1px 3px #0001}}
.card.done{{outline:2px solid #8b7fd6}}
.q{{font-size:17px;font-weight:600;margin:4px 0 12px}} .no{{color:#777;font-weight:400;margin-right:8px}}
.side{{margin:8px 0}} .label{{font-weight:700;margin-bottom:4px}}
.row{{display:flex;gap:6px}} .row img{{width:19%;max-width:170px;aspect-ratio:1;object-fit:cover;border-radius:4px;background:#eee}}
.choice{{display:flex;gap:18px;margin-top:10px;font-size:15px;align-items:center;flex-wrap:wrap}}
.choice input[type=text]{{flex:1;min-width:240px;padding:6px}}
</style></head><body>
<header><b>스타일 검색 블라인드 비교</b>
<label>평가자 ID <input id="annotator" placeholder="예: minseo"></label>
<span id="progress"></span><button onclick="exportCsv()">CSV 내보내기</button></header>
<div class="guide">
<p><b>질문:</b> 위 문장이 요청한 <b>배경 스타일</b>(색감·조명·재질·장소·구도·분위기)에 더 맞는 쪽은 A와 B 중 어디인가요?</p>
<p>제품 종류가 같다는 것은 근거가 아닙니다. 두 쪽 수준이 비슷하면 "비슷함"을 고르세요. 판정이 끝날 때까지 provenance.json을 열지 마세요.
선택은 이 브라우저에 자동 저장되지만, 끝나면 반드시 <b>CSV 내보내기</b>로 파일을 받아 두세요.</p>
</div>
{cards}
<script>
const SHEET_ID = {sheet_id};
const ITEMS = {items};
const KEY = "pref-sheet-" + SHEET_ID;
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ state = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}} }}
function refresh() {{
  let n = 0;
  for (const it of ITEMS) {{
    const s = state[it.query_id] || {{}};
    const card = document.getElementById("card-" + it.query_id);
    card.classList.toggle("done", !!s.choice);
    if (s.choice) n++;
  }}
  document.getElementById("progress").textContent = n + " / " + ITEMS.length + " 완료";
}}
function setChoice(q, v) {{ state[q] = Object.assign(state[q] || {{}}, {{choice: v}}); save(); refresh(); }}
function setNote(q, v) {{ state[q] = Object.assign(state[q] || {{}}, {{notes: v}}); save(); }}
const ann = document.getElementById("annotator");
ann.value = state.__annotator || "";
ann.addEventListener("input", () => {{ state.__annotator = ann.value; save(); }});
for (const it of ITEMS) {{
  const s = state[it.query_id] || {{}};
  if (s.choice) document.querySelector(`input[name="c-${{it.query_id}}"][value="${{s.choice}}"]`).checked = true;
  if (s.notes) document.getElementById("n-" + it.query_id).value = s.notes;
}}
refresh();
function esc(v) {{ v = String(v ?? ""); return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }}
function exportCsv() {{
  const a = ann.value.trim();
  if (!a) {{ alert("평가자 ID를 먼저 입력하세요."); return; }}
  const lines = ["sheet_id,sheet_no,query_id,text_en,choice,annotator_id,notes"];
  for (const it of ITEMS) {{
    const s = state[it.query_id] || {{}};
    lines.push([SHEET_ID, it.sheet_no, it.query_id, it.text_en, s.choice || "", a, s.notes || ""].map(esc).join(","));
  }}
  const blob = new Blob(["\\ufeff" + lines.join("\\n") + "\\n"], {{type: "text/csv"}});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "judgments-" + a + ".csv";
  link.click();
}}
</script></body></html>
"""

CARD = """<div class="card" id="card-{qid}"><div class="q"><span class="no">#{no}</span>{text}</div>
<div class="side"><div class="label">A</div><div class="row">{a}</div></div>
<div class="side"><div class="label">B</div><div class="row">{b}</div></div>
<div class="choice">
<label><input type="radio" name="c-{qid}" value="A" onchange="setChoice('{qid}','A')"> A가 더 맞음</label>
<label><input type="radio" name="c-{qid}" value="B" onchange="setChoice('{qid}','B')"> B가 더 맞음</label>
<label><input type="radio" name="c-{qid}" value="S" onchange="setChoice('{qid}','S')"> 비슷함</label>
<input type="text" id="n-{qid}" placeholder="메모 (선택): 판단 근거" oninput="setNote('{qid}', this.value)">
</div></div>"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--base-results", type=Path, required=True)
    p.add_argument("--lora-results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--thumb-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--root", type=Path, default=ROOT, help="repo root that image_path is relative to")
    p.add_argument("--allow-mock", action="store_true")
    p.add_argument("--names", nargs=2, default=["base", "lora"], metavar=("FIRST", "SECOND"),
                   help="labels for --base-results and --lora-results (win rate is reported for SECOND)")
    args = p.parse_args()
    first_name, second_name = args.names
    if first_name == second_name:
        p.error("--names must differ")

    queries = read_jsonl(args.queries, "query_id")
    base = json.loads(args.base_results.read_text())
    lora = json.loads(args.lora_results.read_text())
    check, differing = "strict (repo validate_comparison)", []
    if base["index_meta"].get("adapter_sha256") is None:
        try:
            validate_comparison(base, lora, queries, args.allow_mock)  # repo check: base vs LoRA
        except ValueError as exc:
            if "unfair" not in str(exc) and "held-out" not in str(exc):
                raise
            differing = validate_relaxed(base, lora, queries, args.allow_mock, need_two_adapters=False)
            check = f"relaxed ({exc}): same gallery ids/metadata/base model verified"
            print(f"NOTE: {check}: {differing}")
    else:
        differing = validate_relaxed(base, lora, queries, args.allow_mock, need_two_adapters=True)
        check = "relaxed (two adapters)" + (f"; source hashes differ: {differing}" if differing else "")

    args.output.mkdir(parents=True, exist_ok=False)
    img_dir = args.output / "images"
    img_dir.mkdir()
    rng = random.Random(args.seed)
    order = list(queries)
    rng.shuffle(order)
    sheet_id = uuid.uuid4().hex[:12]
    items, cards, mapping = [], [], {}
    for no, q in enumerate(order, 1):
        qid = q["query_id"]
        tops = {name: run["rankings"][qid][: args.top_k] for name, run in ((first_name, base), (second_name, lora))}
        if any(len(v) < args.top_k for v in tops.values()):
            raise ValueError(f"{qid}: fewer than {args.top_k} results")
        a_model = first_name if rng.random() < 0.5 else second_name
        b_model = second_name if a_model == first_name else first_name
        ids = {m: [r["image_id"] for r in tops[m]] for m in tops}
        mapping[qid] = {"A": a_model, "B": b_model, "sheet_no": no,
                        "overlap_images": len(set(ids[first_name]) & set(ids[second_name])),
                        "identical_top_k": ids[first_name] == ids[second_name],
                        "ids": ids}

        def strip(model):
            return "".join(
                f'<img loading="lazy" src="{thumb(r["image_path"], img_dir, args.thumb_size, args.root)}" alt="">'
                for r in tops[model]
            )

        cards.append(CARD.format(qid=html.escape(qid), no=no, text=html.escape(q["text_en"]),
                                 a=strip(a_model), b=strip(b_model)))
        items.append({"sheet_no": no, "query_id": qid, "text_en": q["text_en"]})

    page = PAGE.format(cards="\n".join(cards), sheet_id=json.dumps(sheet_id),
                       items=json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    (args.output / "sheet.html").write_text(page, encoding="utf-8")
    with (args.output / "judgments.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sheet_id", "sheet_no", "query_id", "text_en", "choice", "annotator_id", "notes"])
        for it in items:
            w.writerow([sheet_id, it["sheet_no"], it["query_id"], it["text_en"], "", "", ""])
    provenance = {
        "schema_version": "1.0.0",
        "sheet_id": sheet_id,
        "is_mock": bool(base["index_meta"].get("is_mock")),
        "seed": args.seed,
        "top_k": args.top_k,
        "choices": {"A": "upper side", "B": "lower side", "S": "similar / tie"},
        "models": {"first": first_name, "second": second_name},
        "fairness_check": {"mode": check, "differing_source_hashes": differing},
        "inputs_sha256": {"queries": sha256_file(args.queries), "base_results": sha256_file(args.base_results),
                          "lora_results": sha256_file(args.lora_results)},
        "index": {first_name: {"index_id": base["index_meta"].get("index_id"),
                               "adapter_sha256": base["index_meta"].get("adapter_sha256")},
                  second_name: {"index_id": lora["index_meta"].get("index_id"),
                                "adapter_sha256": lora["index_meta"].get("adapter_sha256")},
                  "gallery_split": base["index_meta"].get("gallery_split")},
        "category_cross": {q["query_id"]: q["category_cross"] for q in queries},
        "mapping": mapping,
        "WARNING": "Hidden A/B mapping. Do not open before judging is finished.",
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    identical = sum(m["identical_top_k"] for m in mapping.values())
    print(f"sheet {sheet_id}: {len(items)} queries, identical Top-{args.top_k} for {identical} → {args.output}/sheet.html")


if __name__ == "__main__":
    main()
