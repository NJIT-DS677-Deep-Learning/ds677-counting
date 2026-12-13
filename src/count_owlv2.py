"""Count objects with OWLv2 (open-vocabulary detector) + non-maximum suppression.

Library use:  det = Owlv2Counter(); boxes, scores = det.detect(img, "apple")
              n = count_at(boxes, scores, threshold=0.3)
CLI use:      walk a GenEval-format image folder and write one CSV row per image.
"""
import argparse
import csv
import glob
import json
import os

import torch
from PIL import Image
from torchvision.ops import nms
from tqdm import tqdm
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODEL_ID = "google/owlv2-base-patch16-ensemble"


class Owlv2Counter:
    def __init__(self, device=None, template="a photo of a {}"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.template = template   # text query; "{}" is replaced by the object name
        self.proc = Owlv2Processor.from_pretrained(MODEL_ID)
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(self.device).eval()

    @torch.no_grad()
    def detect(self, image: Image.Image, label: str, min_threshold: float = 0.05):
        """Return all boxes/scores above a low threshold, so the final threshold
        can be swept afterwards without re-running the model."""
        image = image.convert("RGB")
        # OWLv2's text encoder takes at most 16 tokens, so long object phrases are cut to fit
        inputs = self.proc(text=[[self.template.format(label)]], images=image, return_tensors="pt",
                           padding="max_length", truncation=True, max_length=16).to(self.device)
        out = self.model(**inputs)
        side = max(image.size)   # OWLv2 pads the image to a square before resizing
        target = torch.tensor([[side, side]], device=self.device)
        post = getattr(self.proc, "post_process_object_detection", None) \
            or self.proc.post_process_grounded_object_detection
        res = post(out, threshold=min_threshold, target_sizes=target)[0]
        return res["boxes"].cpu(), res["scores"].cpu()


def count_at(boxes, scores, threshold: float, iou: float = 0.5) -> int:
    keep = scores >= threshold
    if keep.sum() == 0:
        return 0
    return int(len(nms(boxes[keep], scores[keep], iou)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="outputs", help="root folder of generated images")
    ap.add_argument("--threshold", type=float, required=True, help="chosen on CountBenchQA")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--template", default="a photo of a {}", help="text query, chosen on CountBenchQA")
    ap.add_argument("--out", default="experiments/results/counts.csv")
    ap.add_argument("--dets-out", default="experiments/results/detections.jsonl",
                    help="raw detections (score >= 0.05) per image, for threshold-sensitivity analysis")
    args = ap.parse_args()

    det = Owlv2Counter(template=args.template)
    metas = sorted(glob.glob(os.path.join(args.images, "**", "metadata.jsonl"), recursive=True))
    print(f"{len(metas)} prompt folders", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f, open(args.dets_out, "w") as fd:
        w = csv.writer(f)
        w.writerow(["model", "wording", "steps", "prompt_idx", "sample", "object",
                    "requested", "predicted", "prompt", "path"])
        for meta_path in tqdm(metas, mininterval=30):
            folder = os.path.dirname(meta_path)
            meta = json.loads(open(meta_path).readline())
            rel = os.path.relpath(folder, args.images).split(os.sep)
            model, wording, steps, idx = rel[-4], rel[-3], rel[-2].replace("steps", ""), rel[-1]
            obj, n = meta["include"][0]["class"], meta["include"][0]["count"]
            for img_path in sorted(glob.glob(os.path.join(folder, "samples", "*.png"))):
                boxes, scores = det.detect(Image.open(img_path), obj)
                pred = count_at(boxes, scores, args.threshold, args.iou)
                w.writerow([model, wording, steps, idx, os.path.basename(img_path), obj,
                            n, pred, meta["prompt"], img_path])
                fd.write(json.dumps({"path": img_path, "requested": n,
                                     "scores": [round(float(x), 4) for x in scores],
                                     "boxes": [[round(float(v), 1) for v in b] for b in boxes]}) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
