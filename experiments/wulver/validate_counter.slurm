#!/bin/bash -l
# Step 1a: validate the OWLv2 counter on CountBenchQA real photos (picks query, threshold, NMS).
#SBATCH --job-name=validate-counter
#SBATCH --output=experiments/wulver/logs/%x_%j.out
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-kp2233
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=2
#SBATCH --time=00:45:00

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
python src/validate_counter.py --out experiments/results/counter_validation.json
