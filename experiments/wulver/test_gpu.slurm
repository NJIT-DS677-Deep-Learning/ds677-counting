#!/bin/bash -l
# First Wulver job: confirm the GPU and PyTorch work. ~1 minute.
#   sbatch experiments/wulver/test_gpu.slurm
#SBATCH --job-name=test-gpu
#SBATCH --output=experiments/wulver/logs/%x_%j.out
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-677-ikoutis-kp2233
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --time=00:10:00

module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /course/2026/fall/ds/677/ikoutis/kp2233/envs/ds677
hostname
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
