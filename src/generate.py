"""Generate images with SD-Turbo / SDXL-Turbo in GenEval's folder format.

outdir/<model>/<wording>/steps<k>/<00000>/metadata.jsonl
                                         /samples/0000.png ... 0003.png

The seeds are fixed per prompt (seed = base_seed + i), so every model, wording and
step setting sees the same noise. This keeps the perturbation study controlled.
"""
import argparse
import json
import os

import torch
from diffusers import AutoPipelineForText2Image
from tqdm import tqdm

MODELS = {"sd-turbo": "stabilityai/sd-turbo", "sdxl-turbo": "stabilityai/sdxl-turbo"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--wording", default="word", help="filter prompts by wording; 'all' keeps all")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--n-images", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--prompts", default="experiments/prompts_extended.jsonl")
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()

    with open(args.prompts) as f:
        rows = [json.loads(l) for l in f]
    if args.wording != "all" and "wording" in rows[0]:
        rows = [r for r in rows if r["wording"] == args.wording]

    pipe = AutoPipelineForText2Image.from_pretrained(
        MODELS[args.model], torch_dtype=torch.float16, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)

    root = os.path.join(args.outdir, args.model, args.wording, f"steps{args.steps}")
    for idx, row in enumerate(tqdm(rows, desc=f"{args.model}/{args.wording}/steps{args.steps}")):
        folder = os.path.join(root, f"{idx:05d}")
        sample_dir = os.path.join(folder, "samples")
        if os.path.exists(os.path.join(sample_dir, f"{args.n_images - 1:04d}.png")):
            continue   # resume after a job that was cut off
        os.makedirs(sample_dir, exist_ok=True)
        with open(os.path.join(folder, "metadata.jsonl"), "w") as f:
            f.write(json.dumps(row) + "\n")

        gens = [torch.Generator("cuda").manual_seed(args.base_seed + i) for i in range(args.n_images)]
        images = pipe(prompt=row["prompt"], num_inference_steps=args.steps, guidance_scale=0.0,
                      num_images_per_prompt=args.n_images, generator=gens).images
        for i, img in enumerate(images):
            img.save(os.path.join(sample_dir, f"{i:04d}.png"))


if __name__ == "__main__":
    main()
