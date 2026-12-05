#!/usr/bin/env python3
"""Blind human sheets for the generation set (EVALUATION.md 2-3).

leakage/   G1+G2 results next to their reference ad. Question: was the reference's product,
           logo or text copied into the generated background? (Y/N). Identical images
           (G1 and G2 got the same reference) are shown once. Score: score_leakage.py
pairwise/  optional G1 vs G2 per (product, query), random A/B. Pairs whose references are
           identical are left out (they produce the same image). Score: score_preference.py
           (models G1 / G2; win rate reported for G2).

--run may be repeated as LABEL=PATH (e.g. s060=... s045=...) to mix runs made with different
adapter scales into ONE blind leakage sheet; score_leakage.py then reports each run
separately. The pairwise sheet uses the first run.

Each folder has sheet.html (+ images/) and provenance.json (do not open before judging).

Example:
  python scripts/make_generation_sheets.py --run s060=results/experiments/generation \
    --run s045=results/experiments/generation-s045 \
    --queries eval/queries.filled.jsonl --output results/experiments/human-sheets
"""

import argparse
import hashlib
import html
import json
from pathlib import Path
import random
import uuid

from PIL import Image

JS = """
const KEY = "gen-sheet-" + SHEET_ID;
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { state = {}; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function refresh() {
  let n = 0;
  for (const it of ITEMS) { const s = state[it.id] || {};
    document.getElementById("card-" + it.id).classList.toggle("done", !!s.choice); if (s.choice) n++; }
  document.getElementById("progress").textContent = n + " / " + ITEMS.length + " 완료";
}
function setChoice(q, v) { state[q] = Object.assign(state[q] || {}, {choice: v}); save(); refresh(); }
function setNote(q, v) { state[q] = Object.assign(state[q] || {}, {notes: v}); save(); }
const ann = document.getElementById("annotator");
ann.value = state.__annotator || "";
ann.addEventListener("input", () => { state.__annotator = ann.value; save(); });
for (const it of ITEMS) { const s = state[it.id] || {};
  if (s.choice) document.querySelector(`input[name="c-${it.id}"][value="${s.choice}"]`).checked = true;
  if (s.notes) document.getElementById("n-" + it.id).value = s.notes; }
refresh();
function esc(v) { v = String(v ?? ""); return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function exportCsv() {
  const a = ann.value.trim();
  if (!a) { alert("평가자 ID를 먼저 입력하세요."); return; }
  const lines = ["sheet_id,sheet_no,query_id,text_en,choice,annotator_id,notes"];
  for (const it of ITEMS) { const s = state[it.id] || {};
    lines.push([SHEET_ID, it.sheet_no, it.id, it.text, s.choice || "", a, s.notes || ""].map(esc).join(",")); }
  const blob = new Blob(["\\ufeff" + lines.join("\\n") + "\\n"], {type: "text/csv"});
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob);
  link.download = FILE_PREFIX + "-" + a + ".csv"; link.click();
}
"""

STYLE = """body{font-family:system-ui,-apple-system,"Apple SD Gothic Neo",sans-serif;margin:0;background:#f6f5fb;color:#1d1b26}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:12px 24px;display:flex;gap:16px;align-items:center;z-index:2;flex-wrap:wrap}
header input{padding:6px 8px;font-size:14px} button{padding:8px 14px;font-size:14px;cursor:pointer}
.guide{max-width:1100px;margin:16px auto;padding:0 24px;font-size:14px;line-height:1.6}
.card{background:#fff;max-width:1100px;margin:16px auto;padding:16px 24px;border-radius:10px;box-shadow:0 1px 3px #0001}
.card.done{outline:2px solid #8b7fd6} .q{font-size:16px;font-weight:600;margin:4px 0 12px} .no{color:#777;font-weight:400;margin-right:8px}
.pair{display:flex;gap:16px;flex-wrap:wrap} .pair figure{margin:0;flex:1;min-width:280px;max-width:420px}
.pair img{width:100%;border-radius:6px;background:#eee} figcaption{font-weight:700;margin-bottom:4px}
.choice{display:flex;gap:18px;margin-top:10px;font-size:15px;align-items:center;flex-wrap:wrap}
.choice input[type=text]{flex:1;min-width:240px;padding:6px}"""


def page(title, guide, cards, sheet_id, items, prefix):
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{STYLE}</style></head><body><header><b>{title}</b>"
            '<label>평가자 ID <input id="annotator" placeholder="예: minseo"></label>'
            '<span id="progress"></span><button onclick="exportCsv()">CSV 내보내기</button></header>'
            f'<div class="guide">{guide}</div>{"".join(cards)}<script>'
            f"const SHEET_ID={json.dumps(sheet_id)};const FILE_PREFIX={json.dumps(prefix)};"
            f"const ITEMS={json.dumps(items, ensure_ascii=False).replace('</', '<' + chr(92) + '/')};"
            f"{JS}</script></body></html>")


def choice_block(item_id, options):
    radios = "".join(f'<label><input type="radio" name="c-{item_id}" value="{v}" '
                     f"onchange=\"setChoice('{item_id}','{v}')\"> {label}</label>" for v, label in options)
    return (f'<div class="choice">{radios}<input type="text" id="n-{item_id}" placeholder="메모 (선택)" '
            f"oninput=\"setNote('{item_id}', this.value)\"></div>")


def copy_img(src, img_dir, size=448):
    data = Path(src).read_bytes()
    name = hashlib.sha256(data).hexdigest()[:16] + ".jpg"
    dest = img_dir / name
    if not dest.exists():
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            im.save(dest, quality=90)
    return "images/" + name, hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="PATH or LABEL=PATH; repeatable")
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cross = {}
    for line in args.queries.read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)
            cross[q["query_id"]] = q.get("category_cross", False)
    runs = []
    for i, spec in enumerate(args.run):
        label, _, path = spec.partition("=") if "=" in spec else (f"run{i + 1}", "", spec)
        runs.append((label, Path(path)))
    if len({label for label, _ in runs}) != len(runs):
        raise SystemExit("run labels must be unique")
    samples = {}  # (label, sample_id) -> sample
    for label, path in runs:
        for mp in sorted((path / "samples").glob("*/metadata.json")):
            meta = json.loads(mp.read_text())
            ev = meta.get("evaluation")
            if ev and meta.get("status") in ("REAL", "CPU_MOCK") and (mp.parent / "result.png").is_file():
                samples[(label, ev["sample_id"])] = {"dir": mp.parent, "ev": ev, "status": meta["status"],
                                                     "run": label, "adapter_scale": meta.get("options", {}).get("adapter_scale")}
    if not samples:
        raise SystemExit("no successful samples")
    is_mock = any(s["status"] == "CPU_MOCK" for s in samples.values())
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)

    # ---------------- leakage ----------------
    ldir = args.output / "leakage"
    (ldir / "images").mkdir(parents=True)
    groups = {}
    for key, s in samples.items():
        if s["ev"]["condition"] in ("G1", "G2") and (s["dir"] / "reference.png").is_file():
            digest = hashlib.sha256((s["dir"] / "result.png").read_bytes()).hexdigest()
            groups.setdefault((s["run"], digest), []).append(key)
    keys = sorted(groups)
    rng.shuffle(keys)
    lsheet = uuid.uuid4().hex[:12]
    cards, items, lmap = [], [], {}
    for no, gkey in enumerate(keys, 1):
        members = groups[gkey]
        s = samples[members[0]]
        item_id = f"L{no:03d}"
        ref_src, _ = copy_img(s["dir"] / "reference.png", ldir / "images")
        gen_src, _ = copy_img(s["dir"] / "result.png", ldir / "images")
        cards.append(f'<div class="card" id="card-{item_id}"><div class="q"><span class="no">#{no}</span></div>'
                     f'<div class="pair"><figure><figcaption>참조 광고</figcaption><img src="{ref_src}"></figure>'
                     f'<figure><figcaption>생성 결과</figcaption><img src="{gen_src}"></figure></div>'
                     + choice_block(item_id, [("Y", "복사됨"), ("N", "복사 안 됨")]) + "</div>")
        items.append({"id": item_id, "sheet_no": no, "text": ""})
        lmap[item_id] = {"run": s["run"], "adapter_scale": s["adapter_scale"],
                         "sample_ids": [sid for _, sid in members],
                         "conditions": sorted({samples[x]["ev"]["condition"] for x in members})}
    guide = ("<p><b>질문:</b> 오른쪽 생성 결과의 <b>배경</b>에, 왼쪽 참조 광고의 <b>제품·로고·글자</b>가 그대로 "
             "복사돼 들어갔나요? 색감이나 분위기가 비슷한 것은 복사가 아닙니다. 가운데 제품은 원본 사진이므로 보지 않습니다.</p>"
             "<p>판정이 끝날 때까지 provenance.json을 열지 마세요. 끝나면 <b>CSV 내보내기</b>를 누르세요.</p>")
    (ldir / "sheet.html").write_text(page("생성 결과 복사(leakage) 확인", guide, cards, lsheet, items, "leakage"),
                                     encoding="utf-8")
    (ldir / "provenance.json").write_text(json.dumps({
        "schema_version": "1.0.0", "kind": "leakage", "sheet_id": lsheet, "is_mock": is_mock,
        "seed": args.seed, "runs": {label: str(path) for label, path in runs}, "items": lmap,
        "WARNING": "Hidden mapping. Do not open before judging is finished."}, indent=2) + "\n")

    # ---------------- pairwise G1 vs G2 ----------------
    pdir = args.output / "pairwise"
    (pdir / "images").mkdir(parents=True)
    first_label, first_path = runs[0]
    first = {sid: s for (label, sid), s in samples.items() if label == first_label}
    pairs = sorted({(s["ev"]["product_id"], s["ev"]["query_id"]) for s in first.values()})
    rng.shuffle(pairs)
    psheet = uuid.uuid4().hex[:12]
    cards, items, mapping, skipped = [], [], {}, []
    no = 0
    for pid, qid in pairs:
        g1, g2 = first.get(f"{pid}__{qid}__G1"), first.get(f"{pid}__{qid}__G2")
        if not g1 or not g2:
            continue
        if g1["ev"]["same_reference_G1_G2"]:
            skipped.append(f"{pid}__{qid}")
            continue
        no += 1
        key = f"{pid}__{qid}"
        a_is_g1 = rng.random() < 0.5
        a, b = (g1, g2) if a_is_g1 else (g2, g1)
        a_src, _ = copy_img(a["dir"] / "result.png", pdir / "images")
        b_src, _ = copy_img(b["dir"] / "result.png", pdir / "images")
        text = g1["ev"]["query_text"]
        cards.append(f'<div class="card" id="card-{key}"><div class="q"><span class="no">#{no}</span>'
                     f'{html.escape(text)}</div><div class="pair"><figure><figcaption>A</figcaption>'
                     f'<img src="{a_src}"></figure><figure><figcaption>B</figcaption><img src="{b_src}"></figure></div>'
                     + choice_block(key, [("A", "A가 더 나음"), ("B", "B가 더 나음"), ("S", "비슷함")]) + "</div>")
        items.append({"id": key, "sheet_no": no, "text": text})
        mapping[key] = {"A": "G1" if a_is_g1 else "G2", "B": "G2" if a_is_g1 else "G1",
                        "sheet_no": no, "overlap_images": 0, "identical_top_k": False}
    guide = ("<p><b>질문:</b> 위 스타일 문장에 <b>더 잘 맞고 더 자연스러운</b> 광고 이미지는 A와 B 중 어느 쪽인가요? "
             "(배경 스타일, 그림자·조명이 제품과 어울리는지) 가운데 제품은 두 쪽이 같습니다.</p>"
             "<p>판정이 끝날 때까지 provenance.json을 열지 마세요. 끝나면 <b>CSV 내보내기</b>를 누르세요.</p>")
    (pdir / "sheet.html").write_text(page("생성 결과 블라인드 비교", guide, cards, psheet, items, "pairwise"),
                                     encoding="utf-8")
    run_meta = json.loads((first_path / "run.json").read_text()) if (first_path / "run.json").is_file() else {}
    (pdir / "provenance.json").write_text(json.dumps({
        "schema_version": "1.0.0", "kind": "generation_pairwise", "sheet_id": psheet, "is_mock": is_mock,
        "seed": args.seed, "run": {first_label: str(first_path)},
        "models": {"first": "G1", "second": "G2"},
        "label_meaning": {"G1": "Base CLIP Top-1 reference", "G2": "LoRA CLIP Top-1 reference"},
        "skipped_same_reference": skipped,
        "index": run_meta.get("models", {}).get("retrieval", {}),
        "inputs_sha256": run_meta.get("inputs_sha256", {}),
        "category_cross": {k: cross.get(k.split("__", 1)[1], False) for k in mapping},
        "mapping": mapping,
        "WARNING": "Hidden A/B mapping. Do not open before judging is finished."}, indent=2) + "\n")
    print(f"leakage: {len(keys)} items ({sum(len(v) for v in groups.values())} samples, runs {[r for r, _ in runs]}) → {ldir}/sheet.html")
    print(f"pairwise: {len(mapping)} pairs, skipped {len(skipped)} with identical references → {pdir}/sheet.html")


if __name__ == "__main__":
    main()
