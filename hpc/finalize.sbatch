#!/bin/bash
#SBATCH --job-name=campus-finalize
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Writes models/fusion.json, then checks test.py end-to-end on the training data.
source hpc/common.sh
python -u train.py --finalize
python -u test.py --data data/data_train.npy --labels data/labels_train.npy --out logs/train_predictions.csv
