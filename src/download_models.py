"""Download every model and dataset the experiments need into the Hugging Face cache.

Run once on the Wulver login node (it only downloads; no computation). Batch jobs then
run with HF_HUB_OFFLINE=1, so compute nodes never need internet access.
"""
import os

from huggingface_hub import snapshot_download

FP16 = ["*.json", "*.txt", "*fp16.safetensors", "tokenizer*/*", "scheduler/*"]
REPOS = {
    "stabilityai/sd-turbo": FP16,
    "stabilityai/sdxl-turbo": FP16,                      # skips the 7 GB single-file checkpoint
    "sd2-community/stable-diffusion-2-1-base": FP16,
    "stable-diffusion-v1-5/stable-diffusion-v1-5": FP16,
    "google/owlv2-base-patch16-ensemble": None,
}

if __name__ == "__main__":
    print("HF_HOME =", os.environ.get("HF_HOME"))
    for repo, patterns in REPOS.items():
        path = snapshot_download(repo, allow_patterns=patterns)
        print("ok", repo, "->", path, flush=True)
    path = snapshot_download("vikhyatk/CountBenchQA", repo_type="dataset")
    print("ok vikhyatk/CountBenchQA ->", path)
