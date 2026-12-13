#!/bin/bash -l
# Step 5: tables, figures and sample images for the report (CPU only).
#SBATCH --job-name=analyze
#SBATCH --output=experiments/wulver/logs/%x_%j.out
#SBATCH --partition=course
#SBATCH --account=2026-fall-ds-677-ikoutis-kp2233
#SBATCH --qos=course
#SBATCH --ntasks=2
#SBATCH --time=00:30:00

module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /course/2026/fall/ds/677/ikoutis/kp2233/envs/ds677
cd /course/2026/fall/ds/677/ikoutis/kp2233/ds677-counting
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
python src/analyze.py --counter vlm --hand-sample 60
python src/analyze.py --counter owl --hand-sample 0
python src/compare_counters.py
python src/export_samples.py
