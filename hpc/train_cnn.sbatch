#!/bin/bash
#SBATCH --job-name=campus-cnn
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out
# One final-model CNN per array task (ensemble member = array index).
source hpc/common.sh
# Retry: GPU runs occasionally crash with a transient cuDNN error.
for attempt in 1 2 3; do
  python -u train.py --cnn-seed "$SLURM_ARRAY_TASK_ID" && exit 0
  echo "attempt $attempt failed, retrying" >&2
done
exit 1
