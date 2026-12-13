---
title: "Can AI Count? Testing How Text-to-Image Models Handle Numbers"
subtitle: "DS 677 Deep Learning, Research Track, Milestone 3 Final Report"
author: "Kalp Patel (kp2233)"
date: "December 2026"
geometry: margin=1in
fontsize: 11pt
mainfont: DejaVu Serif
sansfont: DejaVu Sans
monofont: DejaVu Sans Mono
linestretch: 1.1
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

**Repository:** <https://github.com/NJIT-DS677-Deep-Learning/ds677-counting>

**Video presentation:** (to be added)

> **Claim (approved at the Milestone-2 meeting):** I claim that SDXL-Turbo's exact-count accuracy falls below 20% for prompts asking for 6-10 objects while staying above 50% for prompts asking for 2-3 objects, and I will test it against the smaller SD-Turbo baseline on GenEval-style counting prompts extended to counts 1-10.

> **Short answer:** the claim **holds**. With my main counter, SDXL-Turbo gets **14.6%** of the 6-10 images right (95% CI 10.4-19.2%) and **58.3%** of the 2-3 images (95% CI 49.0-67.7%). The 6-10 part is very solid: it holds for every counter, wording and step setting I tried. The 2-3 part holds on the average, but its confidence interval just touches 50%, and with one of the OWLv2 thresholds it drops below 50%. So I would call it "supported, but not by a big margin".

\newpage

## A. Model and Claim

### A.1 The models: SDXL-Turbo and SD-Turbo

Both models I study are **latent diffusion models** that were *distilled* so they can make an image in one step. A normal latent diffusion model (Stable Diffusion) works in three parts:

1. A **text encoder** (CLIP / OpenCLIP) turns the prompt into a sequence of embeddings.
2. A **UNet** starts from random noise in a small 64x64 latent space and removes the noise step by step (usually 25-50 steps). At every step it reads the text embeddings through cross-attention, and that is how the prompt steers the picture.
3. A **VAE decoder** turns the final latent into the 512x512 RGB image.

The slow part is step 2, because the UNet runs once per step. **SDXL-Turbo** and **SD-Turbo** keep the same three parts but train the UNet to jump to a clean image in 1-4 steps. The training method is **Adversarial Diffusion Distillation (ADD)** (Sauer et al., 2023):

- The **student** UNet starts from the original weights (SDXL 1.0 for SDXL-Turbo, SD 2.1 for SD-Turbo) and learns to denoise from only 4 fixed timesteps.
- An **adversarial loss** keeps one-step images sharp. The discriminator is a *frozen* pretrained vision transformer (DINOv2 ViT-S in the paper) with small trainable heads on several layers, and it also gets the text embedding.
- A **distillation loss** keeps the student close to a frozen **teacher** diffusion model. The student's output is noised again, the teacher denoises it, and the student is pulled toward the teacher's prediction (squared L2). The total loss is the adversarial loss plus 2.5 times the distillation loss.

The ADD paper reports that ADD beats GANs and Latent Consistency Models at one step, and that with 4 steps human raters even prefer ADD-XL over its teacher SDXL. The model cards say to use `guidance_scale=0.0` and 512x512 images.

| | SD-Turbo (baseline) | SDXL-Turbo (main model) |
|---|---|---|
| Distilled from | Stable Diffusion 2.1 | SDXL 1.0 |
| Parameters (model card) | 0.9B | 3B |
| Text encoder(s) | OpenCLIP ViT-H | CLIP ViT-L + OpenCLIP ViT-bigG |
| Steps I used | 1 (and 4 as a side check) | 1 (and 4 as a side check) |
| Guidance | 0.0 | 0.0 |

**Why counting is an interesting test for these models.** Nothing in ADD (or in normal diffusion training) checks the *number* of objects. The adversarial loss rewards images that look real, and the distillation loss copies the teacher, so a distilled model can only count as well as its teacher, or worse. The text encoder is another weak point: CLIP-style encoders learn to match whole images to whole captions, and Paiss et al. (2023) showed that plain CLIP can barely tell "three" from "five".

### A.2 Relation to prior work: GenEval

Common text-to-image metrics such as FID (image quality) and CLIPScore (overall image-text match) give one number per model and can't tell whether the *count* is right. **GenEval** (Ghosh, Hajishirzi & Schmidt, NeurIPS 2023) instead uses an object detector (Mask2Former trained on COCO) as an automatic judge for six specific skills: single object, two objects, **counting**, colors, position and attribute binding. GenEval agrees with human annotators 83% of the time, while humans agree with each other 88% of the time. For counting it keeps detections above a high confidence (0.9) and marks an image correct only if the count matches the prompt exactly.

GenEval found that counting is hard even for strong models (SD v1.5 scored 0.35, SD v2.1 0.44, SDXL 0.39), but it only tests counts of **2, 3 and 4**. My project extends this to counts **1-10**, to the newer one-step Turbo models, and to the question of whether the way the number is written matters.

### A.3 What I changed compared to GenEval

- **Counts 1-10** instead of 2-4, on 12 everyday COCO objects (apple, banana, orange, cup, bottle, book, chair, car, dog, cat, bird, clock).
- **Two counters instead of Mask2Former.** GenEval's evaluation code needs MMDetection 2.x and mmcv-full 1.x, which are built for older PyTorch versions, so I didn't try to fit them into the PyTorch 2.x environment I built on Wulver. Instead I used:
  - **Qwen2.5-VL-3B-Instruct** (main counter): a vision-language model that I ask "How many apples are in this image? Answer with a single number." It never sees the generation prompt.
  - **OWLv2** (`owlv2-base-patch16-ensemble`, cross-check): an open-vocabulary detector plus non-maximum suppression, which is the closest thing to GenEval's detector approach.

  My Milestone-2 plan only had OWLv2. When I checked it on real photos it was much weaker than I expected (Section C.2), so I added the vision-language model and made it the main counter. I report both.
- **Paired seeds:** image *i* of every prompt uses seed *i* for both models and all wordings, so differences come from the model or the wording, not from random luck.

### A.4 Approved claim

> **I claim that SDXL-Turbo's exact-count accuracy falls below 20% for prompts asking for 6-10 objects while staying above 50% for prompts asking for 2-3 objects, and I will test it against the smaller SD-Turbo baseline on GenEval-style counting prompts extended to counts 1-10.**

"Exact-count accuracy" is the fraction of generated images where the counter finds exactly the requested number. The claim is tested in the main setting: number written as a word ("a photo of five apples"), 1 sampling step.

### A.5 Experimental setup

- **Prompts:** 360 prompts from `src/prompts.py` (12 objects x counts 1-10 x 3 wordings). The main wording follows GenEval ("a photo of five apples"). The other two wordings are only for the perturbation study.
- **Generation:** 4 images per prompt (seeds 0-3), 512x512, 1 step, guidance 0.0. That gives 480 images per model per wording (48 per count), 2,880 images for the main grid, plus 960 images at 4 steps.
- **Scoring:** every image is counted by both counters. I report 95% bootstrap confidence intervals (4,000 resamples of images).
- **Compute:** everything ran as batch jobs on Wulver's `course_gpu` partition (one 10 GB A100 MIG slice per job). The job scripts and all logs, including the failed runs, are in `experiments/wulver/`.

## B. Baseline

**What it is.** My baseline is **SD-Turbo**, the smaller model distilled with the same ADD method from Stable Diffusion 2.1.

**Why it is a fair comparison.** It is the simplest sensible alternative to SDXL-Turbo. It is the same method in the same family, just smaller, with a weaker text encoder and a smaller UNet, so the comparison isolates "bigger distilled model vs smaller distilled model". To give it a fair chance I ran it exactly as its model card recommends (1 step, guidance 0, 512x512), with the same 360 prompts and the same seeds as SDXL-Turbo. I also tried 4 steps for both models (Section D.3), and the baseline did not get better with more steps.

**How it performs.**

| Main counter (Qwen2.5-VL-3B) | 2-3 objects | 6-10 objects | all counts 1-10 |
|---|---|---|---|
| SD-Turbo (baseline) | 47.9% [38.5, 58.3] | 8.8% [5.4, 12.5] | 28.3% |
| **SDXL-Turbo** | **58.3% [49.0, 67.7]** | **14.6% [10.4, 19.2]** | **34.8%** |
| *OWLv2 cross-check:* SD-Turbo | 51.0% | 8.8% | 26.7% |
| *OWLv2 cross-check:* SDXL-Turbo | 63.5% | 8.3% | 31.3% |

*Table 1. Exact-count accuracy in the main setting (word, 1 step). Brackets are 95% bootstrap CIs; n = 96 images for 2-3 and 240 for 6-10 per model.*

![Exact-count accuracy against the requested number of objects, main setting, measured with the Qwen2.5-VL-3B counter. Shaded bands are 95% bootstrap CIs (48 images per point). Dashed and dotted lines mark the 50% and 20% thresholds from my claim.](experiments/results/vlm/figures/fig1_accuracy_vs_count.png){width=88%}

Both models are good at **one** object (about 90%), and both fall off quickly after that. SDXL-Turbo is ahead of SD-Turbo at most counts, most clearly at 2-5 (for example 72.9% vs 60.4% at 2, and 33.3% vs 22.9% at 4). For 8 and more objects both models are near the floor, and the confidence bands overlap a lot. So the bigger model counts somewhat better, but not dramatically, and neither model is reliable past 5.

![SDXL-Turbo, "a photo of N apples" for N = 1 to 10 (seed 0). The label under each image shows the number asked for and the number the Qwen counter found. Up to 7 the pictures stay close, but at 8 to 10 the apples start to fill the whole frame.](report/figures/grid_sdxl-turbo.jpg){width=100%}

## C. Replication Anchor

### C.1 Reproducing GenEval's counting score

To check that my pipeline gives sensible numbers, I tried to reproduce a number from the GenEval paper. I used GenEval's own 80 counting prompts (counts 2-4) and GenEval's own generation settings (50 steps, guidance 9.0, seed 42 set once per prompt, 4 images per prompt) with the same two models they report: SD v2.1 and SD v1.5. The original Hugging Face repos for these models are no longer available, so I used their public mirrors (`sd2-community/stable-diffusion-2-1-base` and `stable-diffusion-v1-5/stable-diffusion-v1-5`).

| Model | Published (GenEval, Mask2Former) | Mine with OWLv2 | Mine with Qwen2.5-VL-3B |
|---|---|---|---|
| SD v1.5 | 0.35 | **0.341** [0.288, 0.394] | 0.403 [0.350, 0.456] |
| SD v2.1 | 0.44 | **0.434** [0.378, 0.491] | 0.531 [0.475, 0.588] |

*Table 2. Counting score on GenEval's 80 counting prompts (320 images per model).*

With **OWLv2**, which is a detector like GenEval's Mask2Former, I reproduce both published numbers almost exactly (0.341 vs 0.35, and 0.434 vs 0.44). The published values fall well inside my confidence intervals. With the **Qwen** counter, the scores come out 5-9 points higher than published, but the order is the same (SD v2.1 > SD v1.5 for both counters).

**Why the numbers can differ.** I see four reasons:

1. **The judge is different.** Mask2Former with a 0.9 threshold is strict and misses objects that are blurry or partly hidden, so an image with 3 clear apples and one half-hidden one may still pass as "3". A vision-language model counts more like a person, so it judges these cases differently.
2. **The checkpoint may be slightly different.** I used the 512px SD v2.1-*base* mirror, and I'm not sure if GenEval used this one or the 768px v2.1.
3. **Scheduler and library versions.** GenEval's script uses each model's default scheduler, and the defaults in current `diffusers` may differ from the 2023 versions.
4. **Sample size.** With 320 images, the 95% interval is about ±5 points, so differences of a few points are within noise.

My conclusion is that my generation pipeline reproduces GenEval's setting well. The detector-style counter lands on the published numbers, and the remaining gap for Qwen comes from the judge, not from the images.

### C.2 How much can I trust the counters?

Because the counter is my own choice, I checked both counters on **real photos** first, before using them on any generated image. I used **CountBenchQA** (491 real photos with 2-10 objects), split at random into a tuning half and a test half.

- For **OWLv2** I picked the text query format, the confidence threshold and the NMS overlap on the tuning half only. The first version ("a photo of a chairs", using the plural phrase from the question) got only 35.8% exact on the test half and undercounted by about 3 objects on average. The best setting on the tuning half was to query with just the singular object name ("chair"), threshold 0.25 and NMS IoU 0.3. That reached **46.8% exact** (62.6% within ±1) on the test half, still with a clear undercount (-1.4 on average).
- **Qwen2.5-VL-3B** needed no tuning. On the same test half it got **74.0% exact**, 90.2% within ±1, and its average error was only -0.23.

![Exact-count accuracy of the two counters on the held-out half of CountBenchQA (real photos), by true count.](experiments/results/compare/fig6_counters_on_real_photos.png){width=85%}

Qwen is almost perfect for 2-5 objects (93-100%) but gets weaker for 6-10 (40-67%), and there it slightly *under*counts. This matters for Section E: big counts are measured less precisely, and since the counter tends to under-count on real photos, it should not be inventing the *over*counting I see on generated images. Because of this check, I use Qwen as the main counter and OWLv2 as a cross-check.

**Hand check.** I also counted 60 SDXL-Turbo images myself (main setting, 6 per requested count, picked at random). I used a page that showed only the image and the object name, not the number that was asked for, so I wasn't biased.

| | 1-5 objects (30 images) | 6-10 objects (30 images) | all 60 |
|---|---|---|---|
| Qwen gives the same count as me | 63.3% (83.3% within ±1) | 30.0% (60.0% within ±1) | 46.7% (71.7% within ±1) |
| OWLv2 gives the same count as me | 56.7% (70.0% within ±1) | 33.3% (53.3% within ±1) | 45.0% (61.7% within ±1) |
| **Image has the requested number (my count)** | 50.0% | **10.0%** | 30.0% |

*Table 3. Hand check on 60 SDXL-Turbo images (`experiments/results/vlm/hand_check.csv`).*

By my own count, SDXL-Turbo got 7 of 12 images right at 2-3 objects (58%) and only 3 of 30 at 6-10 (10%). I also saw the same over-counting: 63% of the images had too many objects and only 7% too few. The counters agree with me well for small counts but much less for big ones. For 6-10 objects Qwen usually counted a bit fewer objects than I did, which would make it slightly *over*estimate the model's accuracy there. So, if anything, the real 6-10 accuracy is even lower than the 14.6% I report. This is a small sample (6 images per count), so I use it as a sanity check, not as the main result.

## D. Perturbation Study: Prompt Wording

### D.1 Setup

The controlled change I chose at the Milestone-2 meeting is a **robustness probe on the wording of the number**. I write the same request three ways and keep everything else fixed (model, object, seed, steps, guidance, counter):

- **word:** "a photo of five apples" (the GenEval style, used for the claim)
- **digit:** "a photo of 5 apples"
- **exactly:** "a photo of exactly five apples"

Each wording has 480 images per model, so this part is 2,880 images in total. All of it ran as an 8-task batch array on Wulver (`experiments/wulver/generate.slurm`).

### D.2 Results

![Exact-count accuracy for the three wordings (Qwen counter, 1 step). Each point is 48 images.](experiments/results/vlm/figures/fig2_wording_perturbation.png){width=100%}

| | wording | 2-3 objects | 6-10 objects | all 1-10 |
|---|---|---|---|---|
| SDXL-Turbo | word | 58.3% [49.0, 67.7] | **14.6% [10.4, 19.2]** | **34.8%** |
| | digit | 59.4% [50.0, 68.8] | 10.0% [6.2, 13.8] | 30.2% |
| | exactly | 60.4% [51.0, 69.8] | **5.8% [2.9, 8.8]** | 28.8% |
| SD-Turbo | word | 47.9% [38.5, 58.3] | 8.8% [5.4, 12.5] | 28.3% |
| | digit | 46.9% [37.5, 56.2] | 10.4% [6.7, 14.6] | 27.3% |
| | exactly | 52.1% [41.7, 62.5] | 10.8% [7.1, 15.0] | 27.3% |

*Table 4. Effect of the wording (Qwen counter, 1 step, 95% bootstrap CIs).*

What I found:

- **For small counts (2-3) the wording doesn't matter.** All three are within about 2 points for SDXL-Turbo, well inside the confidence intervals.
- **"exactly" hurts SDXL-Turbo on big counts.** For 6-10 objects, SDXL-Turbo drops from 14.6% with the word to **5.8%** with "exactly". The two confidence intervals don't overlap, so this is a real effect and not noise. A guess at why: "exactly" is a word that rarely shows up in image captions, so it may pull attention away from the number instead of strengthening it.
- **Digits are a little worse than words for SDXL-Turbo** (10.0% vs 14.6% at 6-10), but the intervals overlap, so I can't say this for sure.
- **Count 1 is sensitive to wording.** SDXL-Turbo gets 89.6% for "one apple" but only 64.6% for "1 apple" and 70.8% for "exactly one apple". SD-Turbo shows the same pattern, weaker.
- **SD-Turbo barely reacts to the wording.** All its differences are within noise. This fits the idea that the bigger text encoders in SDXL make it more sensitive to how the prompt is phrased, for better and for worse.

**The claim is robust to the wording.** For all three wordings, SDXL-Turbo stays above 50% at 2-3 objects and below 20% at 6-10.

### D.3 Side check: 1 vs 4 sampling steps

The ADD paper says 4 steps give better images than 1, so I also checked whether more steps help counting (word wording, 960 extra images).

![1 vs 4 sampling steps (Qwen counter).](experiments/results/vlm/figures/fig3_sampling_steps.png){width=100%}

They don't, really. SDXL-Turbo goes from 58.3% to 62.5% at 2-3 and from 14.6% to 15.0% at 6-10. SD-Turbo even gets slightly worse (28.3% to 26.5% overall). All changes are inside the confidence intervals. The ADD paper says extra steps give cleaner images, but for counting it looks like the *number* of objects is already decided in the first step.

## E. Analysis and Outlook

### E.1 Verdict on the claim

| Part of the claim | Main counter (Qwen) | OWLv2 cross-check | Holds? |
|---|---|---|---|
| SDXL-Turbo < 20% at 6-10 | 14.6% [10.4, 19.2] | 8.3% (7.9-8.8% over thresholds 0.15-0.35) | **Yes, clearly**: even the top of the CI is under 20%, both counters and my hand check (10%) agree, and it holds for all wordings and for 4 steps |
| SDXL-Turbo > 50% at 2-3 | 58.3% [49.0, 67.7] | 63.5% at the chosen threshold (59.4% at 0.15, 47.9% at 0.35) | **Yes on average** (my hand check: 7 of 12), but the CI reaches down to 49% and one OWLv2 threshold falls below 50% |
| SDXL-Turbo better than SD-Turbo | higher in both ranges | higher at 2-3, same at 6-10 | **Partly**: clearly better at small counts, about the same for large counts |

![SDXL-Turbo and SD-Turbo accuracy by requested count, measured with both counters (main setting). The two counters disagree on exact values, but both put SDXL-Turbo under 20% for 6-10 objects.](experiments/results/compare/fig7_claim_both_counters.png){width=100%}

My overall verdict is that **the claim holds**. The large-count part is very well supported. The small-count part is supported by both counters at their chosen settings, but only by a few points, so with this sample size I can't rule out that the true value is right around 50%.

### E.2 Where the model breaks

![Where the counts land for SDXL-Turbo (main setting, Qwen counter). Each row is one requested number (48 images); outlined cells are correct.](experiments/results/vlm/figures/fig4_count_confusion_sdxl.png){width=90%}

1. **The models over-count, they don't under-count.** In the main setting SDXL-Turbo makes *too many* objects in 59% of images and too few in only 6%. For SD-Turbo it's 60% vs 12%. The median error grows with the requested number (SDXL-Turbo: 0 extra objects at 1-2, +1 at 3-5, +2 to +3 at 6-8, +5 to +6 at 9-10). The figure shows this: almost all images sit on or to the right of the diagonal.
2. **"Many" becomes "a pile".** For 9 and 10 requested objects, more than half of SDXL-Turbo's images were counted as 15 or more. So for large numbers the model seems to draw a crowd that fills the frame instead of a specific number. My reading is that the model knows "a lot of apples" but not the difference between 9 and 15 apples.
3. **Counting gets hard very early.** The big drop is between 2 objects (72.9%) and 3 objects (43.8%). So the problem isn't only large numbers: even three is unreliable.
4. **Some objects are much harder than others.** Over counts 1-10 in the main setting, SDXL-Turbo is best on dogs (62.5%), bottles (55%) and cups (55%), and worst on oranges (12.5%), cars (12.5%) and bananas (17.5%). Food items often appear in piles or bunches in photos (a bunch of bananas, a bowl of oranges), which may be why the model tends to add more of them.
5. **The two counters agree less as the count grows.** On generated images they give the same count 81% of the time for 1 object but only 11% of the time for 10 objects. That's partly because the counters themselves are weaker for big numbers (Section C.2), so the exact percentages for 8-10 objects should be read with caution. The *direction* of my results (a big drop, mostly over-counting, below 20% for 6-10) is the same with both counters, though.

### E.3 Limitations

- **The counter is a model too.** Qwen gets 74% of real photos exactly right, and only 40-67% for 6-10 objects. On my hand check it matched my count for only 30% of the 6-10 images. My numbers for large counts are therefore approximate. I tried to handle this with a second counter, real-photo validation, my own hand check and the threshold check above.
- **12 objects and 4 seeds.** Each point in Figure 1 is only 48 images, which is why the confidence bands are wide.
- **One resolution and no guidance.** I used the Turbo models as their model cards recommend. Other settings could behave differently.

### E.4 Outlook: what could come next

- **Counter-in-the-loop generation.** Since one-step generation is very fast, a simple fix is to make several images and let a counter like Qwen keep only the ones with the right number. For 2-3 objects, where single-image accuracy is around 60%, picking the best of 4 should already work most of the time.
- **Counting as a reward.** The counter can be used as a reward signal to fine-tune the generator (for example with reward fine-tuning or preference optimization), so the model is actually trained to care about the number.
- **Layout first, then image.** For large counts, a two-stage approach could help: first place N boxes (for example with a language model), then generate the image inside those boxes with a layout-conditioned model. Then the number is fixed before the image is drawn.
- **New uses.** Exact counts matter for product photos ("a pack of six bottles"), counting books for kids, and synthetic training data for counting models. An automatic counting check like mine could act as a quality gate before such images are published or used for training.

## Engineering notes (what went wrong along the way)

- **Out of memory on the shared GPU slice.** My first SDXL-Turbo runs crashed with CUDA out-of-memory. The 10 GB MIG slice was shared with my other jobs. I fixed it with `enable_model_cpu_offload()`, which keeps only the active part of the pipeline on the GPU. The failed runs' logs are kept in `experiments/wulver/logs/`.
- **An old `datasets` library.** The course environment has `datasets` 1.1.1, which can't load CountBenchQA, so I read the parquet file directly with pandas.
- **OWLv2's 16-token text limit.** Some CountBenchQA object phrases were too long for OWLv2's text encoder, so I truncate the query to 16 tokens.
- **Plural vs singular queries.** Asking OWLv2 for "a photo of a chairs" was clearly worse than "chair". Small details in the query changed the counter's accuracy by more than 10 points.

## References

- Ghosh, D., Hajishirzi, H., & Schmidt, L. (2023). GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment. *NeurIPS 2023.* arXiv:2310.11513.
- Sauer, A., Lorenz, D., Blattmann, A., & Rombach, R. (2023). Adversarial Diffusion Distillation. arXiv:2311.17042.
- Stability AI. SDXL-Turbo and SD-Turbo model cards. huggingface.co/stabilityai/sdxl-turbo, huggingface.co/stabilityai/sd-turbo.
- Minderer, M., Gritsenko, A., & Houlsby, N. (2023). Scaling Open-Vocabulary Object Detection (OWLv2). *NeurIPS 2023.*
- Bai, S. et al. (2025). Qwen2.5-VL Technical Report. arXiv:2502.13923.
- Paiss, R., Ephrat, A., Tov, O., et al. (2023). Teaching CLIP to Count to Ten. *ICCV 2023.* (CountBench)
- CountBenchQA dataset: huggingface.co/datasets/vikhyatk/CountBenchQA.
