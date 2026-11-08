"""Validate the OWLv2 counter on CountBenchQA (real photos, 2-10 objects).

The photos are split in half at random. The detection threshold is tuned on the
first half and accuracy is reported on the second half, so the reported number is
not tuned on the data it is measured on.
"""
import argparse
import json
import random
import re
from collections import defaultdict

from datasets import load_dataset
from tqdm import tqdm

from count_owlv2 import Owlv2Counter, count_at

THRESHOLDS = [round(0.05 * k, 2) for k in range(2, 13)]   # 0.10 ... 0.60


def object_from_question(q: str) -> str:
    m = re.search(r"[Hh]ow many (.+?) (?:are|is) (?:there|in|visible)", q)
    return m.group(1) if m else q


def metrics(pairs):
    n = len(pairs)
    exact = sum(p == t for p, t in pairs) / n
    within1 = sum(abs(p - t) <= 1 for p, t in pairs) / n
    mae = sum(abs(p - t) for p, t in pairs) / n
    return {"n": n, "exact": round(exact, 4), "within1": round(within1, 4), "mae": round(mae, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results/counter_validation.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset("vikhyatk/CountBenchQA", split="test")
    det = Owlv2Counter()
    records = []
    for ex in tqdm(ds, desc="detecting"):
        label = object_from_question(ex["question"])
        boxes, scores = det.detect(ex["image"], label)
        records.append((boxes, scores, int(ex["number"])))

    idx = list(range(len(records)))
    random.Random(args.seed).shuffle(idx)
    tune, test = idx[: len(idx) // 2], idx[len(idx) // 2:]

    tune_scores = {}
    for thr in THRESHOLDS:
        pairs = [(count_at(records[i][0], records[i][1], thr), records[i][2]) for i in tune]
        tune_scores[thr] = metrics(pairs)
    best = max(THRESHOLDS, key=lambda t: tune_scores[t]["exact"])

    test_pairs = [(count_at(records[i][0], records[i][1], best), records[i][2]) for i in test]
    per_count = defaultdict(list)
    for p, t in test_pairs:
        per_count[t].append((p, t))

    result = {
        "best_threshold": best,
        "tune_sweep": tune_scores,
        "test": metrics(test_pairs),
        "test_by_count": {k: metrics(v) for k, v in sorted(per_count.items())},
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"best_threshold": best, "test": result["test"]}, indent=2))


if __name__ == "__main__":
    main()
