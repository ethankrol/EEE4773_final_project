#!/bin/bash
# One-time setup on HiPerGator: GPU-enabled conda env under /blue.
# Usage (on a login node):  bash hpc/setup_env.sh [group]
set -euo pipefail
GROUP=${1:-$(id -gn)}   # default: your primary group
BASE=/blue/$GROUP/$USER
if ! mkdir -p "$BASE/envs" 2>/dev/null; then BASE=$HOME; fi   # no /blue access -> home dir
ENV_DIR=${ENV_DIR:-$BASE/envs/campus-scenes}
module load conda
if [ -d "$ENV_DIR/conda-meta" ]; then
  conda env update -p "$ENV_DIR" -f environment.yml      # re-run after a failed/partial setup
else
  conda env create -p "$ENV_DIR" -f environment.yml
fi
conda run -p "$ENV_DIR" pip install "tensorflow[and-cuda]==2.21.0"
echo "Env ready: conda activate $ENV_DIR"
