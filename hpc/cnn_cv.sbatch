#!/bin/bash
#SBATCH --job-name=campus-cv
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out
# One CV fold per array task. Pass the tag and any ablation flags after the script name:
#   sbatch hpc/cnn_cv.sbatch noaug --no-aug
source hpc/common.sh
TAG=${1:?usage: sbatch hpc/cnn_cv.sbatch <tag> [cnn_cv flags]}; shift
# Retry: GPU runs occasionally crash with a transient cuDNN error.
for attempt in 1 2 3; do
  python -u -m src.experiments.cnn_cv --tag "$TAG" --fold "$SLURM_ARRAY_TASK_ID" "$@" && exit 0
  echo "attempt $attempt failed, retrying" >&2
done
exit 1
