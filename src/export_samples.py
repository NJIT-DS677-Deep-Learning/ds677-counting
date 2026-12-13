"""Export small JPEG copies of generated images for the report, slides and hand check.

  report/figures/grid_<model>.jpg     one image per requested count (1-10), same object and seed
  report/figures/hand_check/*.jpg     the stratified hand-check sample listed in hand_check.csv
"""
import csv
import glob
import json
import os

from PIL import Image, ImageDraw

OUT = "report/figures"
OBJ = "apple"


def find(model, n, wording="word", steps=1, sample=0, obj=OBJ):
    for meta in glob.glob(f"outputs/{model}/{wording}/steps{steps}/*/metadata.jsonl"):
        m = json.loads(open(meta).readline())
        if m["include"][0]["class"] == obj and m["include"][0]["count"] == n:
            return os.path.join(os.path.dirname(meta), "samples", f"{sample:04d}.png")
    return None


def main():
    os.makedirs(os.path.join(OUT, "hand_check"), exist_ok=True)
    counts = {}   # main counter (Qwen2.5-VL-3B)
    with open("experiments/results/counts_vlm.csv") as f:
        for r in csv.DictReader(f):
            counts[r["path"]] = r["predicted_vlm"]

    for model in ["sdxl-turbo", "sd-turbo"]:
        tiles = []
        for n in range(1, 11):
            p = find(model, n)
            if p:
                im = Image.open(p).convert("RGB").resize((256, 256))
                bar = Image.new("RGB", (256, 30), "white")
                ImageDraw.Draw(bar).text((8, 8), f"asked {n}  |  detected {counts.get(p, '?')}", fill="black")
                tile = Image.new("RGB", (256, 286), "white")
                tile.paste(im, (0, 0))
                tile.paste(bar, (0, 256))
                tiles.append(tile)
        if tiles:
            grid = Image.new("RGB", (256 * 5 + 4 * 6, 286 * 2 + 6), "white")
            for i, t in enumerate(tiles):
                grid.paste(t, (4 + (i % 5) * 262, (i // 5) * 292))
            grid.save(os.path.join(OUT, f"grid_{model}.jpg"), quality=88)
            print("wrote grid", model)

    hc = "experiments/results/vlm/hand_check.csv"
    if os.path.exists(hc):
        with open(hc) as f:
            for i, r in enumerate(csv.DictReader(f)):
                Image.open(r["path"]).convert("RGB").resize((384, 384)).save(
                    os.path.join(OUT, "hand_check", f"{i:03d}_asked{r['requested']}.jpg"), quality=85)
        print("wrote hand-check images")


if __name__ == "__main__":
    main()
