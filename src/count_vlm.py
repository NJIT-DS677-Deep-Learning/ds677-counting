"""Second counter: ask a vision-language model (Qwen2.5-VL-3B-Instruct) "How many X are in the image?".

Used as an independent cross-check of the OWLv2 counter. It is validated on the same
CountBenchQA test half and then run on the generated images.

  python src/count_vlm.py validate --out experiments/results/vlm_validation.json
  python src/count_vlm.py count --images outputs --out experiments/results/counts_vlm.csv
"""
import argparse
import csv
import glob
import io
import json
import os
import random
import re
from collections import defaultdict

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15}


class VlmCounter:
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16).to("cuda").eval()

    @torch.no_grad()
    def count(self, image, plural_label):
        msgs = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": f"How many {plural_label} are in this image? Answer with a single number."}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=[image.convert("RGB")], return_tensors="pt").to("cuda")
        out = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        ans = self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse_number(ans), ans


def parse_number(ans):
    m = re.search(r"\d+", ans)
    if m:
        return int(m.group())
    for w, v in WORDS.items():
        if re.search(rf"\b{w}\b", ans.lower()):
            return v
    return -1


def metrics(pairs):
    n = len(pairs)
    return {"n": n, "exact": round(sum(p == t for p, t in pairs) / n, 4),
            "within1": round(sum(abs(p - t) <= 1 for p, t in pairs) / n, 4),
            "mae": round(sum(abs(p - t) for p, t in pairs) / n, 3),
            "mean_signed_error": round(sum(p - t for p, t in pairs) / n, 3)}


def validate(args):
    import pandas as pd
    from huggingface_hub import snapshot_download
    from validate_counter import object_from_question
    root = snapshot_download("vikhyatk/CountBenchQA", repo_type="dataset")
    ds = pd.read_parquet(glob.glob(f"{root}/data/test-*.parquet")[0]).to_dict("records")
    idx = list(range(len(ds)))
    random.Random(0).shuffle(idx)          # same split as validate_counter.py
    test = idx[len(idx) // 2:]
    vc = VlmCounter()
    pairs, per = [], defaultdict(list)
    for i in tqdm(test, mininterval=30):
        ex = ds[i]
        n, _ = vc.count(Image.open(io.BytesIO(ex["image"]["bytes"])), object_from_question(ex["question"]))
        t = int(ex["number"])
        pairs.append((n, t))
        per[t].append((n, t))
    res = {"model": MODEL_ID, "split": "CountBenchQA test half (seed 0)", "test": metrics(pairs),
           "test_by_count": {k: metrics(v) for k, v in sorted(per.items())}}
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps(res["test"]), flush=True)


def plural(obj, n):
    return obj if n == 1 else obj + "s"


def count(args):
    vc = VlmCounter()
    metas = sorted(glob.glob(os.path.join(args.images, "**", "metadata.jsonl"), recursive=True))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "wording", "steps", "prompt_idx", "sample", "object", "requested", "predicted_vlm",
                    "answer", "path"])
        for meta_path in tqdm(metas, mininterval=30):
            folder = os.path.dirname(meta_path)
            meta = json.loads(open(meta_path).readline())
            rel = os.path.relpath(folder, args.images).split(os.sep)
            model, wording, steps, idx = rel[-4], rel[-3], rel[-2].replace("steps", ""), rel[-1]
            if args.only_steps1 and steps != "1" and wording != "geneval":
                continue
            obj, n = meta["include"][0]["class"], meta["include"][0]["count"]
            for img_path in sorted(glob.glob(os.path.join(folder, "samples", "*.png"))):
                pred, ans = vc.count(Image.open(img_path), obj + "s")
                w.writerow([model, wording, steps, idx, os.path.basename(img_path), obj, n, pred, ans.strip(), img_path])
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--out", default="experiments/results/vlm_validation.json")
    c = sub.add_parser("count")
    c.add_argument("--images", default="outputs")
    c.add_argument("--out", default="experiments/results/counts_vlm.csv")
    c.add_argument("--only-steps1", action="store_true")
    a = ap.parse_args()
    validate(a) if a.cmd == "validate" else count(a)
