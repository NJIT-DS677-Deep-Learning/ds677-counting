"""Generate images in GenEval's folder format.

outdir/<model>/<wording>/steps<k>/<00000>/metadata.jsonl
                                         /samples/0000.png ... 0003.png

Two seeding modes:
  * default ("paired"): image i of every prompt uses seed base_seed + i, so every
    model, wording and step setting sees the same starting noise. This keeps the
    baseline comparison and the perturbation study controlled.
  * --geneval-seeding: reproduces GenEval's own script (seed 42 set once per prompt,
    4 samples drawn one after another). Used for the replication anchor.
"""
import argparse
import json
import os

import torch
from diffusers import AutoPipelineForText2Image
from tqdm import tqdm

MODELS = {
    "sd-turbo": "stabilityai/sd-turbo",
    "sdxl-turbo": "stabilityai/sdxl-turbo",
    "sd21": "sd2-community/stable-diffusion-2-1-base",     # mirror of SD v2.1-base
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",  # mirror of SD v1.5
}
TURBO = {"sd-turbo", "sdxl-turbo"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--wording", default="word",
                    help="keep prompts with this wording ('all' keeps all); also the output folder name")
    ap.add_argument("--tag", default=None, help="keep only GenEval prompts with this tag, e.g. counting")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--guidance", type=float, default=None,
                    help="classifier-free guidance; default 0.0 for Turbo models, 9.0 otherwise (GenEval)")
    ap.add_argument("--n-images", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--geneval-seeding", action="store_true")
    ap.add_argument("--prompts", default="experiments/prompts_extended.jsonl")
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()
    guidance = args.guidance if args.guidance is not None else (0.0 if args.model in TURBO else 9.0)

    with open(args.prompts) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if args.tag:
        rows = [r for r in rows if r.get("tag") == args.tag]
    if args.wording != "all" and "wording" in rows[0]:
        rows = [r for r in rows if r["wording"] == args.wording]
    print(f"{len(rows)} prompts | model={args.model} steps={args.steps} guidance={guidance}", flush=True)

    pipe = AutoPipelineForText2Image.from_pretrained(
        MODELS[args.model], torch_dtype=torch.float16, variant="fp16")
    if args.model == "sdxl-turbo":
        # SDXL does not fit next to other jobs on a shared 10 GB MIG slice: keep only the
        # active sub-model (text encoders / UNet / VAE) on the GPU.
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    if args.model not in TURBO:
        pipe.safety_checker = None   # GenEval scores the raw generations

    root = os.path.join(args.outdir, args.model, args.wording, f"steps{args.steps}")
    for idx, row in enumerate(tqdm(rows, desc=f"{args.model}/{args.wording}/steps{args.steps}", mininterval=30)):
        folder = os.path.join(root, f"{idx:05d}")
        sample_dir = os.path.join(folder, "samples")
        if os.path.exists(os.path.join(sample_dir, f"{args.n_images - 1:04d}.png")):
            continue   # resume after a job that was cut off
        os.makedirs(sample_dir, exist_ok=True)
        with open(os.path.join(folder, "metadata.jsonl"), "w") as f:
            f.write(json.dumps(row) + "\n")

        if args.geneval_seeding:
            g = torch.Generator("cuda").manual_seed(42)
            images = [pipe(prompt=row["prompt"], num_inference_steps=args.steps,
                           guidance_scale=guidance, generator=g).images[0]
                      for _ in range(args.n_images)]
        else:
            gens = [torch.Generator("cuda").manual_seed(args.base_seed + i) for i in range(args.n_images)]
            images = pipe(prompt=row["prompt"], num_inference_steps=args.steps, guidance_scale=guidance,
                          num_images_per_prompt=args.n_images, generator=gens).images
        for i, img in enumerate(images):
            img.save(os.path.join(sample_dir, f"{i:04d}.png"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
