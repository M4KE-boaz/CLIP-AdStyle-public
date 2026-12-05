#!/usr/bin/env python3
"""Compare caption formats (five-field v2 vs sentence-only) on the same images.

Text metrics (CPU): length, CLIP token count, duplicate captions, opener
concentration, distinct-n, and product-category leakage measured against the
manifest ``category`` (from bg60k_info.txt).

Optional ``--clip``: pretrained (NOT fine-tuned) CLIP image-text alignment as a
proxy for how well each text describes its own image: mean CLIPScore and
text->image retrieval over the whole gallery (exact image and same pHash group).
Leakage inflates retrieval because product words are highly discriminative, so
retrieval is reported next to leakage, never alone.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Words in category names that describe audience/style, not the product itself.
CATEGORY_STOP = {
    "and", "or", "for", "of", "the", "with", "men", "women", "mens", "womens", "children", "child",
    "kids", "infants", "toddlers", "baby", "casual", "sports", "sport", "national", "japanese",
    "korean", "swiss", "second-hand", "set", "other", "supplies", "products", "accessories",
    "business", "formal", "wireless", "portable", "smart", "home", "large", "small", "dried",
    "instant", "flat", "screen", "decorative", "protective", "cover", "case", "gift", "box", "glass",
}
WORD = re.compile(r"[a-z][a-z\-]+")


def words(text):
    return WORD.findall(text.lower())


def stem(word):
    for suffix in ("es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def category_terms(category):
    return {stem(w) for w in words(category or "") if w not in CATEGORY_STOP and len(w) >= 3}


def leaks(text, category):
    terms = category_terms(category)
    return bool(terms) and bool(terms & {stem(w) for w in words(text)})


def fields_concat(record):
    return " ".join(f"{record[f].rstrip('.')}." for f in ("palette", "lighting", "background", "composition"))


def text_metrics(texts, categories, tokenizer=None):
    """texts/categories: dicts image_id -> str. Returns summary dict."""
    ids = sorted(texts, key=int)
    counts = Counter(texts[i] for i in ids)
    openers = Counter(" ".join(words(texts[i])[:3]) for i in ids)
    lengths = [len(texts[i].split()) for i in ids]
    bigrams, unigram_vocab = Counter(), set()
    for i in ids:
        tokens = words(texts[i])
        unigram_vocab.update(tokens)
        bigrams.update(zip(tokens, tokens[1:]))
    leak_ids = [i for i in ids if leaks(texts[i], categories.get(i))]
    product_word = sum("product" in words(texts[i]) for i in ids)
    out = {
        "n": len(ids),
        "words_median": statistics.median(lengths),
        "words_mean": round(statistics.fmean(lengths), 2),
        "unique_texts": len(counts),
        "images_sharing_text": sum(c for c in counts.values() if c > 1),
        "top_openers": [[o, c, round(c / len(ids), 3)] for o, c in openers.most_common(5)],
        "top1_opener_share": round(openers.most_common(1)[0][1] / len(ids), 3),
        "vocab_size": len(unigram_vocab),
        "distinct_2": round(len(bigrams) / max(1, sum(bigrams.values())), 4),
        "category_leak_images": len(leak_ids),
        "category_leak_rate": round(len(leak_ids) / len(ids), 4),
        "mentions_word_product": product_word,
        "leak_examples": [[i, categories.get(i), texts[i]] for i in leak_ids[:8]],
    }
    if tokenizer is not None:
        lens = [len(tokenizer(texts[i])["input_ids"]) for i in ids]
        out.update(clip_tokens_max=max(lens), clip_tokens_median=statistics.median(lens),
                   clip_tokens_over_77=sum(n > 77 for n in lens))
    return out


def clip_metrics(variants, image_paths, groups, model_id, batch=256, device="cuda", clean_ids=None):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_id, local_files_only=True).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
    ids = sorted(image_paths, key=int)
    feats = []
    with torch.no_grad():
        for s in range(0, len(ids), batch):
            imgs = [Image.open(image_paths[i]).convert("RGB") for i in ids[s:s + batch]]
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device)
            feats.append(torch.nn.functional.normalize(model.visual_projection(model.vision_model(pixel_values=px).pooler_output), dim=-1))
    img = torch.cat(feats)
    group_of = [groups[i] for i in ids]
    results = {}
    for name, texts in variants.items():
        tf = []
        with torch.no_grad():
            for s in range(0, len(ids), batch):
                enc = proc(text=[texts[i] for i in ids[s:s + batch]], return_tensors="pt", padding=True,
                           truncation=True, max_length=77).to(device)
                tf.append(torch.nn.functional.normalize(model.text_projection(model.text_model(**enc).pooler_output), dim=-1))
        txt = torch.cat(tf)
        sims = txt @ img.T  # text i -> all images
        own = sims.diag()
        ranks = (sims > own[:, None]).sum(1)  # 0 = top1
        order = sims.topk(10, dim=1).indices.cpu().tolist()
        group_hit1 = sum(group_of[order[k][0]] == group_of[k] for k in range(len(ids)))
        group_hit10 = sum(any(group_of[j] == group_of[k] for j in order[k]) for k in range(len(ids)))
        n = len(ids)
        results[name] = {
            "clipscore_mean": round(float((100 * own.clamp(min=0)).mean()), 2),
            "t2i_R@1": round(float((ranks < 1).float().mean()), 4),
            "t2i_R@10": round(float((ranks < 10).float().mean()), 4),
            "t2i_median_rank": int(ranks.float().median()) + 1,
            "t2i_group_R@1": round(group_hit1 / n, 4),
            "t2i_group_R@10": round(group_hit10 / n, 4),
            "gallery_size": n,
        }
        if clean_ids:
            mask = torch.tensor([i in clean_ids for i in ids], device=ranks.device)
            r = ranks[mask]
            results[name].update({"clean_queries": int(mask.sum()),
                                  "clean_t2i_R@1": round(float((r < 1).float().mean()), 4),
                                  "clean_t2i_R@10": round(float((r < 10).float().mean()), 4),
                                  "clean_t2i_median_rank": int(r.float().median()) + 1})
    return results


def load(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "valid" and not r.get("is_mock"):
                out[r["image_id"]] = r
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--fields", type=Path, required=True)
    p.add_argument("--sentence", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clip", action="store_true")
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--sample-out", type=Path, help="write N random side-by-side rows (JSONL) for visual review")
    p.add_argument("--sample-n", type=int, default=24)
    p.add_argument("--seed", type=int, default=11)
    a = p.parse_args()
    manifest = {json.loads(l)["image_id"]: json.loads(l)
                for l in a.manifest.read_text(encoding="utf-8").splitlines() if l.strip()}
    fields, sentence = load(a.fields), load(a.sentence)
    ids = sorted(set(fields) & set(sentence) & set(manifest), key=int)
    cats = {i: manifest[i].get("category") for i in ids}
    variants = {
        "fields.style_caption_en": {i: fields[i]["style_caption_en"] for i in ids},
        "fields.concat4": {i: fields_concat(fields[i]) for i in ids},
        "sentence_only": {i: sentence[i]["style_caption_en"] for i in ids},
    }
    try:
        from transformers import CLIPTokenizer
        tok = CLIPTokenizer.from_pretrained(a.clip_model, local_files_only=True)
    except Exception:  # noqa: BLE001 - tokenizer is optional for CPU runs
        tok = None
    report = {"n_common": len(ids), "categories_present": sum(c is not None for c in cats.values()),
              "text": {k: text_metrics(v, cats, tok) for k, v in variants.items()}}
    if a.clip:
        paths = {i: str(a.root / manifest[i]["image_path"]) for i in ids}
        groups = {i: manifest[i]["duplicate_group_id"] for i in ids}
        # queries where NO variant mentions the product category: removes the leakage advantage
        clean = {i for i in ids if not any(leaks(v[i], cats[i]) for v in variants.values())}
        report["clip_pretrained"] = {"model": a.clip_model, "note": "pretrained, not fine-tuned; proxy only",
                                     **clip_metrics(variants, paths, groups, a.clip_model, clean_ids=clean)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if a.sample_out:
        pick = random.Random(a.seed).sample(ids, a.sample_n)
        a.sample_out.write_text("".join(json.dumps({
            "image_id": i, "category": cats[i], "image_path": manifest[i]["image_path"],
            **{k: v[i] for k, v in variants.items()}}, ensure_ascii=False) + "\n" for i in pick), encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in ("words_median", "top1_opener_share", "images_sharing_text",
                                              "category_leak_rate", "distinct_2")}
                      for k, v in report["text"].items()}, indent=2))
    if a.clip:
        print(json.dumps(report["clip_pretrained"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
