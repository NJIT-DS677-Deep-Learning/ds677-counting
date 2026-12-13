#!/bin/bash -l
# Step 2: generate images with the Turbo models. One array task per configuration:
#   0-5: {sd-turbo, sdxl-turbo} x {word, digit, exactly}, 1 step  (baseline + wording perturbation)
#   6-7: {sd-turbo, sdxl-turbo} x word, 4 steps                    (sampling-steps check)
#SBATCH --job-name=generate
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-kp2233
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=2
#SBATCH --time=02:00:00
#SBATCH --array=0-7

module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /course/2026/fall/ds/677/ikoutis/kp2233/envs/ds677
export HF_HOME=/course/2026/fall/ds/677/ikoutis/kp2233/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
cd /course/2026/fall/ds/677/ikoutis/kp2233/ds677-counting
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODELS=(sd-turbo sdxl-turbo)
WORDINGS=(word digit exactly)
T=$SLURM_ARRAY_TASK_ID
if [ $T -lt 6 ]; then MODEL=${MODELS[$((T / 3))]}; WORDING=${WORDINGS[$((T % 3))]}; STEPS=1
else MODEL=${MODELS[$((T - 6))]}; WORDING=word; STEPS=4; fi
echo "task $T: model=$MODEL wording=$WORDING steps=$STEPS"
python src/generate.py --model $MODEL --wording $WORDING --steps $STEPS \
    --prompts experiments/prompts_extended.jsonl --outdir outputs
