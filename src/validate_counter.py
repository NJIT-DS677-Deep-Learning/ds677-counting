"""Validate the OWLv2 counter on CountBenchQA (real photos, 2-10 objects).

The photos are split in half at random. All counter settings (text query format,
detection threshold, NMS overlap) are chosen on the first half ("tune") only, and the
accuracy is reported on the second half ("test"), so the reported number is not tuned
on the data it is measured on.
"""
import argparse
import glob
import io
import json
import random
import re
from collections import defaultdict

import pandas as pd
from huggingface_hub import snapshot_download
from PIL import Image
from tqdm import tqdm

from count_owlv2 import Owlv2Counter, count_at

THRESHOLDS = [round(0.05 * k, 2) for k in range(2, 13)]   # 0.10 ... 0.60
IOUS = [0.3, 0.5, 0.7]
TEMPLATES = ["a photo of a {}", "{}"]
IRREGULAR = {"people": "person", "children": "child", "men": "man", "women": "woman", "mice": "mouse",
             "geese": "goose", "feet": "foot", "teeth": "tooth", "sheep": "sheep", "fish": "fish",
             "knives": "knife", "leaves": "leaf", "wolves": "wolf", "loaves": "loaf", "shelves": "shelf"}


def object_from_question(q: str) -> str:
    m = re.search(r"[Hh]ow many (.+?) (?:are|is) (?:there|in|visible)", q)
    return m.group(1) if m else q


def singular(phrase: str) -> str:
    """Singularize the last word of a noun phrase ("red apples" -> "red apple")."""
    words = phrase.split()
    if not words:
        return phrase
    w = words[-1].lower()
    if w in IRREGULAR:
        s = IRREGULAR[w]
    elif w.endswith("ies") and len(w) > 4:
        s = w[:-3] + "y"
    elif w.endswith(("ches", "shes", "sses", "xes", "zes")):
        s = w[:-2]
    elif w.endswith("s") and not w.endswith("ss"):
        s = w[:-1]
    else:
        s = w
    return " ".join(words[:-1] + [s])


def metrics(pairs):
    n = len(pairs)
    exact = sum(p == t for p, t in pairs) / n
    within1 = sum(abs(p - t) <= 1 for p, t in pairs) / n
    mae = sum(abs(p - t) for p, t in pairs) / n
    bias = sum(p - t for p, t in pairs) / n
    return {"n": n, "exact": round(exact, 4), "within1": round(within1, 4), "mae": round(mae, 3),
            "mean_signed_error": round(bias, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results/counter_validation.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # read the parquet file directly (the course env ships an old `datasets` library)
    root = snapshot_download("vikhyatk/CountBenchQA", repo_type="dataset")
    ds = pd.read_parquet(glob.glob(f"{root}/data/test-*.parquet")[0]).to_dict("records")
    print(len(ds), "CountBenchQA photos", flush=True)

    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)
    tune, test = idx[: len(idx) // 2], idx[len(idx) // 2:]

    det = Owlv2Counter()
    images = [Image.open(io.BytesIO(ex["image"]["bytes"])).convert("RGB") for ex in ds]
    truth = [int(ex["number"]) for ex in ds]
    plural = [object_from_question(ex["question"]) for ex in ds]
    label_forms = {"plural": plural, "singular": [singular(p) for p in plural]}

    # detections for every query variant (template x label form)
    dets = {}
    for tmpl in TEMPLATES:
        for form, labels in label_forms.items():
            det.template = tmpl
            key = f"{tmpl} | {form}"
            dets[key] = [det.detect(im, lab) for im, lab in tqdm(zip(images, labels), total=len(images),
                                                                desc=key, mininterval=30)]

    # choose variant, threshold and NMS overlap on the tune half
    sweep = []
    for key, d in dets.items():
        for thr in THRESHOLDS:
            for iou in IOUS:
                pairs = [(count_at(*d[i], thr, iou), truth[i]) for i in tune]
                sweep.append({"variant": key, "threshold": thr, "iou": iou, **metrics(pairs)})
    best = max(sweep, key=lambda r: (r["exact"], r["within1"]))
    tmpl, form = [s.strip() for s in best["variant"].split("|")]
    print("best on tune half:", best, flush=True)

    d = dets[best["variant"]]
    test_pairs = [(count_at(*d[i], best["threshold"], best["iou"]), truth[i]) for i in test]
    per_count = defaultdict(list)
    for p, t in test_pairs:
        per_count[t].append((p, t))

    # how the original setting (plural label, "a photo of a {}", best threshold) does on test, for reference
    d0 = dets["a photo of a {} | plural"]
    ref = max((r for r in sweep if r["variant"] == "a photo of a {} | plural"), key=lambda r: r["exact"])
    ref_test = metrics([(count_at(*d0[i], ref["threshold"], ref["iou"]), truth[i]) for i in test])

    result = {
        "best_template": tmpl,
        "best_label_form": form,
        "best_threshold": best["threshold"],
        "best_iou": best["iou"],
        "tune_best": best,
        "test": metrics(test_pairs),
        "test_by_count": {k: metrics(v) for k, v in sorted(per_count.items())},
        "reference_plural_template_test": ref_test,
        "best_per_variant_tune": {k: max((r for r in sweep if r["variant"] == k), key=lambda r: r["exact"])
                                  for k in dets},
        "sweep": sweep,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ["best_template", "best_label_form", "best_threshold",
                                             "best_iou", "test", "reference_plural_template_test"]}, indent=2))


if __name__ == "__main__":
    main()
