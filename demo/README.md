# Demo

`demo.ipynb` walks through the whole pipeline on a small example: it generates "a photo of N apples" for N = 1-10 with SDXL-Turbo and SD-Turbo, counts the apples with the Qwen2.5-VL-3B counter, and shows each image with what was asked and what was counted. It also runs the wording perturbation ("five" vs "5" vs "exactly five") and loads the full result tables from `experiments/results/`.

It runs on a free Google Colab T4 GPU in about 10 minutes. `build_demo.py` is the script that writes the notebook.
