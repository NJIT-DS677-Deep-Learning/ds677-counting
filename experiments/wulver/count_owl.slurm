#!/bin/bash -l
# Step 4a: count objects in every generated image with OWLv2 (cross-check counter).
#SBATCH --job-name=count-owl
#SBATCH --output=experiments/wulver/logs/%x_%j.out
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-kp2233
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=2
#SBATCH --time=03:00:00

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
V=experiments/results/counter_validation.json
THRESH=$(python -c "import json;print(json.load(open('$V'))['best_threshold'])")
IOU=$(python -c "import json;print(json.load(open('$V'))['best_iou'])")
TEMPLATE=$(python -c "import json;print(json.load(open('$V'))['best_template'])")
echo "counter settings from CountBenchQA: threshold=$THRESH iou=$IOU template='$TEMPLATE'"
python src/count_owlv2.py --images outputs --threshold $THRESH --iou $IOU --template "$TEMPLATE" \
    --out experiments/results/counts.csv --dets-out experiments/results/detections.jsonl
