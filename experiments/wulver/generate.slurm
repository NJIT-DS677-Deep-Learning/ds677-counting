#!/bin/bash -l
# Batch generation on Wulver: one array task per (model, wording) = 6 tasks.
#
#   sbatch experiments/wulver/generate.slurm
#
#SBATCH --job-name=count-gen
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out
#SBATCH --error=experiments/wulver/logs/%x_%A_%a.err
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-677-ikoutis-kp2233
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=2
#SBATCH --time=02:00:00
#SBATCH --array=0-5

set -euo pipefail
module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /course/2026/fall/ds/677/ikoutis/kp2233/envs/ds677

MODELS=(sd-turbo sdxl-turbo)
WORDINGS=(word digit exactly)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 3))]}
WORDING=${WORDINGS[$((SLURM_ARRAY_TASK_ID % 3))]}
STEPS=${STEPS:-1}

export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
echo "task $SLURM_ARRAY_TASK_ID: $MODEL / $WORDING / steps=$STEPS on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python src/generate.py --model "$MODEL" --wording "$WORDING" --steps "$STEPS" \
    --prompts experiments/prompts_extended.jsonl --outdir outputs
