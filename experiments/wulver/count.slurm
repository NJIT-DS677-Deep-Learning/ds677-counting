#!/bin/bash -l
# Count objects in all generated images, then analyze. Submit after generate.slurm:
#   sbatch --dependency=afterok:<GEN_JOB_ID> --export=ALL,THRESH=0.30 experiments/wulver/count.slurm
#
#SBATCH --job-name=count-owl
#SBATCH --output=experiments/wulver/logs/%x_%j.out
#SBATCH --error=experiments/wulver/logs/%x_%j.err
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-677-ikoutis-kp2233
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=2
#SBATCH --time=02:00:00

set -euo pipefail
module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /course/2026/fall/ds/677/ikoutis/kp2233/envs/ds677

python src/count_owlv2.py --images outputs --threshold "${THRESH:?set THRESH from counter_validation.json}" \
    --out experiments/results/counts.csv
python src/analyze.py --counts experiments/results/counts.csv --outdir experiments/results --hand-sample 100
