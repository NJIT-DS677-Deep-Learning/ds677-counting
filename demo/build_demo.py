"""Builds demo/demo.ipynb from the cells below (python demo/build_demo.py)."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md("""# Can AI Count? Demo notebook

In this notebook I show step by step how I test whether text-to-image models draw the **number** of objects a prompt asks for.

**My claim:** SDXL-Turbo's exact-count accuracy falls below 20% for prompts asking for 6-10 objects while staying above 50% for prompts asking for 2-3 objects, tested against the smaller SD-Turbo baseline on GenEval-style counting prompts with counts 1-10.

**Input and output of each stage**

| Stage | Input | Model | Output |
|---|---|---|---|
| 1. Generate | a prompt like `"a photo of three apples"` | SDXL-Turbo or SD-Turbo (1 sampling step) | a 512x512 image |
| 2. Count | the image + the question `"How many apples are in this image?"` | Qwen2.5-VL-3B-Instruct (vision-language model) | a number, e.g. `4` |
| 3. Score | requested count vs counted number | - | **correct** only if they are equal |

This is the same idea as the GenEval benchmark (Ghosh et al., NeurIPS 2023): an automatic judge checks one skill, here counting. GenEval uses an object detector as the judge. I tried a detector too (OWLv2), but on real photos it was much less accurate than the vision-language model, so I use Qwen2.5-VL as the main counter. Details are in the report.

**Runtime:** you need a GPU. On Google Colab: *Runtime -> Change runtime type -> T4 GPU*. The whole notebook takes about 10 minutes. The models don't all fit on a T4 at once, so I first make all the images, free the GPU, and then load the counter."""))

C.append(md("## 1. Install and import"))
C.append(code("""!pip -q install diffusers transformers accelerate safetensors

import gc, torch
import matplotlib.pyplot as plt
from diffusers import AutoPipelineForText2Image

assert torch.cuda.is_available(), "Switch the runtime to a GPU first."
print(torch.cuda.get_device_name(0))"""))

C.append(md("""## 2. The image generators

* **SDXL-Turbo** (`stabilityai/sdxl-turbo`, 3B parameters per its model card) is SDXL 1.0 distilled with *Adversarial Diffusion Distillation* (ADD), so it makes an image in 1-4 steps instead of 25-50.
* **SD-Turbo** (`stabilityai/sd-turbo`, 0.9B parameters) is the same distillation applied to the smaller Stable Diffusion 2.1. This is my **baseline**.

I run both the way their model cards recommend: 1 step, `guidance_scale=0.0`, 512x512. Image *i* of every prompt always uses seed *i*, so both models start from the same noise."""))
C.append(code("""WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]

def prompt_for(n, obj="apple", wording="word"):
    noun = obj if n == 1 else obj + "s"
    if wording == "word":
        return f"a photo of {WORDS[n-1]} {noun}"
    if wording == "digit":
        return f"a photo of {n} {noun}"
    return f"a photo of exactly {WORDS[n-1]} {noun}"

def make_images(repo, prompts, seed=0):
    pipe = AutoPipelineForText2Image.from_pretrained(repo, torch_dtype=torch.float16, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)
    out = {}
    for key, p in prompts.items():
        g = torch.Generator("cuda").manual_seed(seed)
        out[key] = pipe(prompt=p, num_inference_steps=1, guidance_scale=0.0, generator=g).images[0]
    del pipe; gc.collect(); torch.cuda.empty_cache()
    return out

# counts 1-10 for apples, plus the three wordings for "five apples"
prompts = {("word", n): prompt_for(n) for n in range(1, 11)}
prompts.update({(w, 5): prompt_for(5, wording=w) for w in ["digit", "exactly"]})

images = {}
for name, repo in [("SDXL-Turbo", "stabilityai/sdxl-turbo"), ("SD-Turbo", "stabilityai/sd-turbo")]:
    images[name] = make_images(repo, prompts)
    print(name, "done:", len(images[name]), "images")

images["SDXL-Turbo"][("word", 3)]"""))

C.append(md("""## 3. The counter (Qwen2.5-VL-3B)

The counter only sees the image and the question "How many apples are in this image? Answer with a single number." It never sees the prompt, so it can't just repeat the number that was asked for.

Before trusting it, I checked it on **real photos** with known counts (the CountBenchQA test half, 246 photos with 2-10 objects). There it gets the exact count right 74% of the time and is within +-1 for 90% of the photos (see `experiments/results/vlm_validation.json`). It isn't perfect, so in the report I also compare it with a second counter and check a sample by hand."""))
C.append(code("""import re
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

QWEN = "Qwen/Qwen2.5-VL-3B-Instruct"
proc = AutoProcessor.from_pretrained(QWEN, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(QWEN, torch_dtype=torch.float16).to("cuda").eval()

@torch.no_grad()
def count_objects(image, plural_label="apples"):
    msgs = [{"role": "user", "content": [{"type": "image"},
            {"type": "text", "text": f"How many {plural_label} are in this image? Answer with a single number."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[image.convert("RGB")], return_tensors="pt").to("cuda")
    out = vlm.generate(**inputs, max_new_tokens=8, do_sample=False)
    answer = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    m = re.search(r"\\d+", answer)
    return int(m.group()) if m else -1

print("counted:", count_objects(images["SDXL-Turbo"][("word", 3)]))"""))

C.append(md("""## 4. One prompt, every count from 1 to 10

This is my main experiment in miniature: the same object and the same seed, with only the number in the prompt changing. Each panel shows what was **asked** and what the counter **found** (green = correct, red = wrong)."""))
C.append(code("""def show_sweep(model):
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    hits = 0
    for n, ax in zip(range(1, 11), axes.ravel()):
        img = images[model][("word", n)]
        found = count_objects(img)
        hits += found == n
        ax.imshow(img); ax.axis("off")
        ax.set_title(f"asked {n} | counted {found}", color="green" if found == n else "red")
    fig.suptitle(f"{model}: {hits}/10 exact", fontsize=14)
    plt.tight_layout(); plt.show()

show_sweep("SDXL-Turbo")"""))
C.append(code("""show_sweep("SD-Turbo")"""))

C.append(md("""## 5. My perturbation: does the way the number is written matter?

In the project I change **only one thing**, how the number is written, and keep the model, seed, steps and object fixed:
`"five apples"` vs `"5 apples"` vs `"exactly five apples"`."""))
C.append(code("""for model in images:
    for w in ["word", "digit", "exactly"]:
        print(f"{model:11s} | {prompts[(w, 5)]:30s} | counted {count_objects(images[model][(w, 5)])}")"""))

C.append(md("""## 6. Full results from my Wulver runs

The full study has **4 seeds x 12 objects x 10 counts x 3 wordings** per model (2,880 images), plus a 4-step run and a replication of GenEval's own counting prompts with SD 2.1 and SD 1.5. Everything ran as batch jobs on Wulver (`experiments/wulver/`), and the result tables are in `experiments/results/`. This cell loads the claim check straight from the repo."""))
C.append(code("""import pandas as pd
BASE = "https://raw.githubusercontent.com/NJIT-DS677-Deep-Learning/ds677-counting/main/experiments/results/"
pd.read_csv(BASE + "vlm/claim_check.csv").round(3)"""))
C.append(code("""pd.read_csv(BASE + "vlm/replication.csv").round(3)"""))

C.append(md("""## 7. Things to try

* Change the object: `prompt_for(n, obj="dog")`, and count with `count_objects(img, "dogs")`.
* Try 4 sampling steps instead of 1 in `make_images`.
* Look at what goes wrong for large counts: do the models add too many objects or too few?"""))

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}
nbf.write(nb, "demo/demo.ipynb")
print("wrote demo/demo.ipynb with", len(C), "cells")
