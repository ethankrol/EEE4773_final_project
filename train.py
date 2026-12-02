"""Train the final campus-scene model (CNN ensemble + handcrafted SVM) from scratch.

    python train.py                      # everything, sequentially (uses config.py)
    python train.py --data data/data_train.npy --labels data/labels_train.npy --out models

Split into parallel jobs (e.g. a SLURM array on HiPerGator, see hpc/):
    python train.py --cnn-seed 3         # train only CNN #3 -> models/cnn_3.keras
    python train.py --svm-only           # train only the SVM -> models/svm.joblib
    python train.py --finalize           # write models/fusion.json from the saved models

Hyperparameters (incl. the fusion weight and unknown threshold chosen by cross-validation,
see src/experiments/) live in config.py.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

import config
from src.data import load_images


def train(data_path=config.DATA_PATH, labels_path=config.LABELS_PATH,
          out_dir=config.MODEL_DIR, cnn_seeds=None, train_svm=True,
          cnn_cfg=None, svm_cfg=None, fusion=None):
    """Train models on the full labelled set, save them to `out_dir`, write fusion.json.

    cnn_seeds: which ensemble members to train (default: all of config.CNN["ensemble_size"]).
    """
    cnn_cfg = dict(config.CNN, **(cnn_cfg or {}))
    svm_cfg = dict(config.SVM, **(svm_cfg or {}))
    fusion = dict(config.FUSION, **(fusion or {}))
    if cnn_seeds is None:
        cnn_seeds = range(cnn_cfg["ensemble_size"]) if fusion["cnn_weight"] > 0 else []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images, labels = load_images(data_path, labels_path)
    print(f"Training on {len(images)} images, class counts {np.bincount(labels).tolist()}")

    if len(cnn_seeds):
        import tensorflow as tf
        from src.models.cnn import train_cnn

        print(f"TensorFlow {tf.__version__}, GPUs: {tf.config.list_physical_devices('GPU') or 'NONE (CPU only)'}",
              flush=True)
        for seed in cnn_seeds:
            start = time.time()
            model, _ = train_cnn(images, labels, cnn_cfg, seed=seed, verbose=2)
            model.save(out_dir / f"cnn_{seed}.keras")
            print(f"CNN seed {seed} saved ({time.time() - start:.0f}s)", flush=True)

    if train_svm and fusion["cnn_weight"] < 1:
        from src.models.svm import SceneSvm

        start = time.time()
        svm = SceneSvm(svm_cfg).fit(images, labels).compact()
        joblib.dump(svm, out_dir / "svm.joblib", compress=3)
        print(f"SVM saved ({time.time() - start:.0f}s)", flush=True)

    return finalize(out_dir, cnn_cfg, fusion)


def finalize(out_dir=config.MODEL_DIR, cnn_cfg=None, fusion=None):
    """Write fusion.json listing every saved CNN; test.py reads this file."""
    cnn_cfg = dict(config.CNN, **(cnn_cfg or {}))
    fusion = dict(config.FUSION, **(fusion or {}))
    out_dir = Path(out_dir)
    cnn_files = sorted(p.name for p in out_dir.glob("cnn_*.keras"))
    meta = {"cnn_files": cnn_files, "cnn_weight": fusion["cnn_weight"],
            "unknown_threshold": fusion["unknown_threshold"],
            "cnn_config": {"image_size": cnn_cfg["image_size"], "tta": cnn_cfg["tta"]},
            "class_names": config.CLASS_NAMES}
    json.dump(meta, open(out_dir / "fusion.json", "w"), indent=2)
    has_svm = (out_dir / "svm.joblib").exists()
    print(f"fusion.json written: {len(cnn_files)} CNN(s), SVM {'found' if has_svm else 'MISSING'}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=config.DATA_PATH)
    parser.add_argument("--labels", default=config.LABELS_PATH)
    parser.add_argument("--out", default=config.MODEL_DIR)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cnn-seed", type=int, help="train only this CNN ensemble member")
    group.add_argument("--svm-only", action="store_true", help="train only the SVM")
    group.add_argument("--finalize", action="store_true", help="only write fusion.json")
    args = parser.parse_args()
    if args.finalize:
        finalize(args.out)
    elif args.cnn_seed is not None:
        train(args.data, args.labels, args.out, cnn_seeds=[args.cnn_seed], train_svm=False)
    elif args.svm_only:
        train(args.data, args.labels, args.out, cnn_seeds=[], train_svm=True)
    else:
        train(args.data, args.labels, args.out)
