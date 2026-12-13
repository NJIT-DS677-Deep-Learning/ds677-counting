# Can AI Count? Testing How Text-to-Image Models Handle Numbers

**DS 677 Deep Learning | Research Track | NJIT**

> **Claim** (approved at the Milestone-2 meeting):
> I claim that SDXL-Turbo's exact-count accuracy falls below 20% for prompts asking for 6-10 objects while staying above 50% for prompts asking for 2-3 objects, and I will test it against the smaller SD-Turbo baseline on GenEval-style counting prompts extended to counts 1-10.

- **Demo notebook:** [`demo/demo.ipynb`](demo/demo.ipynb) (runs on a free Colab GPU)
- **Report:** `report/` (final PDF on Canvas)
- **Wulver job scripts and logs:** [`experiments/wulver/`](experiments/wulver/)

## Project at a glance

| Component | What I did |
|---|---|
| **A. Model and Claim** | SDXL-Turbo (`stabilityai/sdxl-turbo`), a one-step model distilled from SDXL with Adversarial Diffusion Distillation, studied with the GenEval idea of using an automatic judge for one skill (counting). |
| **B. Baseline** | SD-Turbo (`stabilityai/sd-turbo`): the smaller model distilled the same way from SD 2.1, run with the same prompts, seeds and settings. |
| **C. Replication Anchor** | GenEval's 80 original counting prompts with SD v2.1 and SD v1.5, using GenEval's own settings (50 steps, guidance 9.0, seed 42, 4 images per prompt), compared with the published counting scores (0.44 and 0.35). |
| **D. Perturbation Study** | Robustness probe on prompt wording: `five apples` vs `5 apples` vs `exactly five apples`, with everything else fixed. Side check: 1 vs 4 sampling steps. |
| **E. Analysis and Outlook** | Accuracy against requested count, over- vs under-counting, per-object failures, and how much the counter itself can be trusted. |

**Counting the objects.** I count objects in every image with two different automatic counters, and I checked both on real photos first (CountBenchQA test half, 246 photos with 2-10 objects):

- **Qwen2.5-VL-3B-Instruct** (main counter): asked "How many apples are in this image?". 74% exact and 90% within +-1 on real photos.
- **OWLv2** (`google/owlv2-base-patch16-ensemble`, cross-check): an open-vocabulary detector plus NMS. Its query format, threshold and NMS overlap were chosen on the other half of CountBenchQA only. It was much weaker on real photos and tends to undercount.

## Data

- **Extended prompts** (`experiments/prompts_extended.jsonl`, from `src/prompts.py`): 12 COCO objects x counts 1-10 x 3 wordings = 360 prompts, 4 images each
- **GenEval prompts** (`experiments/geneval_metadata.jsonl`), from https://github.com/djghosh13/geneval (80 counting prompts, counts 2-4)
- **CountBenchQA** (real photos, used only to check the counters): https://huggingface.co/datasets/vikhyatk/CountBenchQA

No generated images or model weights are committed (see `.gitignore`). A few example images are in `report/figures/`.

## Repository layout

```
README.md             # claim statement at the top; links; how to run
report/               # report drafts and final PDF source
src/                  # code
experiments/          # scripts, configs, results
└── wulver/           # Wulver job scripts and logs
demo/                 # self-contained demo notebook
```

| File | What it does |
|---|---|
| `src/prompts.py` | builds the 360 counting prompts |
| `src/generate.py` | generates images in GenEval's folder format (paired seeds, or GenEval's own seeding with `--geneval-seeding`) |
| `src/validate_counter.py` | checks OWLv2 on CountBenchQA and picks its settings on the tuning half |
| `src/count_owlv2.py` | counts objects with OWLv2 + NMS |
| `src/count_vlm.py` | checks Qwen2.5-VL-3B on CountBenchQA (`validate`) and counts objects with it (`count`) |
| `src/analyze.py` | tables and figures for one counter (`--counter vlm` or `--counter owl`) |
| `src/compare_counters.py` | compares the two counters |
| `src/export_samples.py` | small example images for the report and the hand check |
| `src/download_models.py` | downloads all models once on the login node |

## How to run (Wulver)

All steps run as batch jobs from the repo folder. The models are downloaded once on the login node, and the jobs run offline.

```bash
python src/download_models.py                      # login node, downloads only

sbatch experiments/wulver/validate_counter.slurm   # 1a. check OWLv2 on real photos
sbatch experiments/wulver/validate_vlm.slurm       # 1b. check Qwen2.5-VL-3B on real photos
sbatch experiments/wulver/generate.slurm           # 2.  SD-Turbo / SDXL-Turbo images (8 array tasks)
sbatch experiments/wulver/replicate.slurm          # 3.  GenEval prompts with SD 2.1 and SD 1.5
sbatch experiments/wulver/count_owl.slurm          # 4a. count with OWLv2
sbatch experiments/wulver/count_vlm.slurm          # 4b. count with Qwen2.5-VL-3B
sbatch experiments/wulver/analyze.slurm            # 5.  tables, figures, example images
```

Each job uses one 10 GB A100 MIG slice on `course_gpu` (the analysis job is CPU only). Logs go to `experiments/wulver/logs/`.

## References

- Ghosh, D., Hajishirzi, H., & Schmidt, L. (2023). *GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment.* NeurIPS 2023. https://arxiv.org/abs/2310.11513
- Sauer, A., Lorenz, D., Blattmann, A., & Rombach, R. (2023). *Adversarial Diffusion Distillation.* https://arxiv.org/abs/2311.17042
- Minderer, M., Gritsenko, A., & Houlsby, N. (2023). *Scaling Open-Vocabulary Object Detection* (OWLv2). NeurIPS 2023.
- Bai, S. et al. (2025). *Qwen2.5-VL Technical Report.*
- Paiss, R. et al. (2023). *Teaching CLIP to Count to Ten* (CountBench). ICCV 2023.
