#!/bin/bash -l
# Step 3 (replication anchor): GenEval's 80 original counting prompts with SD v2.1-base
# and SD v1.5, using GenEval's own settings (50 steps, guidance 9.0, seed 42, 4 images/prompt).
#SBATCH --job-name=replicate
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-kp2233
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=2
#SBATCH --time=02:00:00
#SBATCH --array=0-1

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
MODELS=(sd21 sd15)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
python src/generate.py --model $MODEL --tag counting --wording geneval --steps 50 --guidance 9.0 \
    --geneval-seeding --prompts experiments/geneval_metadata.jsonl --outdir outputs
