#!/bin/bash
# Submit a 5-fold CNN CV run (parallel) + merge step.
# Usage:  bash hpc/submit_cv.sh <tag> [cnn_cv flags]
#   e.g.  GROUP=eel5840 bash hpc/submit_cv.sh noaug --no-aug
set -euo pipefail
# GROUP=eel5840 bash hpc/submit_cv.sh ...  -> bill to that account/QOS and use /blue/eel5840/$USER.
# Without GROUP: your primary group and Slurm's default account.
if [ -n "${GROUP:-}" ]; then A=(--account="$GROUP" --qos="$GROUP"); else A=(); GROUP=$(id -gn); fi
export GROUP
# Partition: Slurm default unless PARTITION=<name> is set (see `sinfo -s`).
G=(); [ -n "${PARTITION:-}" ] && G=(--partition="$PARTITION")
# QOS limits: CPUS / MEM per GPU job (default 4 / 12gb), MAX_PARALLEL array tasks at once (default 5).
#   e.g. CPUS=2 MAX_PARALLEL=1 GROUP=eel5840 bash hpc/submit_train.sh
G+=(--cpus-per-task="${CPUS:-4}" --mem="${MEM:-12gb}" --array="0-4%${MAX_PARALLEL:-5}")
TAG=${1:?tag required}; shift
folds=$(sbatch --parsable "${A[@]}" "${G[@]}" hpc/cnn_cv.sbatch "$TAG" "$@")
merge=$(sbatch --parsable "${A[@]}" --dependency=afterok:$folds --job-name=campus-merge \
        --cpus-per-task=2 --mem=8gb --time=00:15:00 --output="logs/merge_${TAG}_%j.out" \
        --wrap="source hpc/common.sh && python -u -m src.experiments.cnn_cv --tag $TAG --merge $*")
echo "submitted: folds $folds, merge $merge -> results/cnn_${TAG}/metrics.json"
