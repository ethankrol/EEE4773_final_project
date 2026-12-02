#!/bin/bash
#SBATCH --job-name=campus-svm
#SBATCH --cpus-per-task=2
#SBATCH --mem=12gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
source hpc/common.sh
python -u train.py --svm-only
