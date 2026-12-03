"""Train the final campus-scene model (CNN ensemble + handcrafted SVM) from scratch.

    python train.py                # everything (settings in config.py)
    python train.py --cnn-seed 3   # only CNN #3
    python train.py --svm-only     # only the SVM(s)
    python train.py --finalize     # only write models/fusion.json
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
    """Train the CNN ensemble and SVM on all labelled images and save them to `out_dir`."""
    cnn_cfg = dict(config.CNN, **(cnn_cfg or {}))
    svm_cfg = dict(config.SVM, **(svm_cfg or {}))
    fusion = dict(config.FUSION, **(fusion or {}))
    stack = fusion["rule"] == "stack"
    if cnn_seeds is None:
        cnn_seeds = range(cnn_cfg["ensemble_size"]) if stack or fusion["cnn_weight"] > 0 else []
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
            save_inference_model(model, out_dir / f"cnn_{seed}.keras")
            print(f"CNN seed {seed} saved ({time.time() - start:.0f}s)", flush=True)

    if train_svm and (stack or fusion["cnn_weight"] < 1):
        from src.models.svm import SceneSvm, fit_svm_bag

        start = time.time()
        if svm_cfg["bag_size"] > 1:
            for i, svm in enumerate(fit_svm_bag(images, labels, svm_cfg, svm_cfg["bag_size"])):
                joblib.dump(svm, out_dir / f"svm_{i}.joblib", compress=3)
        else:
            svm = SceneSvm(svm_cfg).fit(images, labels).compact()
            joblib.dump(svm, out_dir / "svm.joblib", compress=3)
        print(f"SVM saved ({time.time() - start:.0f}s)", flush=True)

    return finalize(out_dir, cnn_cfg, fusion, svm_cfg)


def save_inference_model(model, path):
    """Save the model without optimizer state (about 3x smaller)."""
    import keras

    clean = keras.models.clone_model(model)
    clean.set_weights(model.get_weights())
    clean.save(path)


def finalize(out_dir=config.MODEL_DIR, cnn_cfg=None, fusion=None, svm_cfg=None):
    """Write fusion.json listing the saved models and fusion settings (read by test.py)."""
    cnn_cfg = dict(config.CNN, **(cnn_cfg or {}))
    svm_cfg = dict(config.SVM, **(svm_cfg or {}))
    fusion = dict(config.FUSION, **(fusion or {}))
    meta = {"fusion_rule": fusion["rule"], "cnn_weight": fusion["cnn_weight"],
            "unknown_score": fusion["unknown_score"],
            "unknown_threshold": fusion["unknown_threshold"]}
    if config.SELECTED_FUSION.exists():
        selected = json.load(open(config.SELECTED_FUSION))
        meta.update({k: selected[k] for k in ("fusion_rule", "cnn_weight", "stacker",
                                              "unknown_score", "unknown_threshold")})
        print(f"fusion settings from {config.SELECTED_FUSION.name}: rule={meta['fusion_rule']}, "
              f"tuned on CNN run {selected['source']}")
    elif meta["fusion_rule"] == "stack":
        raise SystemExit("rule 'stack' needs stacker weights: run python -m src.experiments.fusion")
    out_dir = Path(out_dir)
    cnn_files = sorted(p.name for p in out_dir.glob("cnn_*.keras"))
    if svm_cfg["bag_size"] > 1:
        svm_files = [f"svm_{i}.joblib" for i in range(svm_cfg["bag_size"])]
    else:
        svm_files = ["svm.joblib"]
    meta.update({"cnn_files": cnn_files, "svm_files": svm_files,
                 "cnn_config": {"image_size": cnn_cfg["image_size"], "tta": cnn_cfg["tta"],
                                "tta_scales": list(cnn_cfg["tta_scales"])},
                 "lighting": {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in config.LIGHTING.items()},
                 "class_names": config.CLASS_NAMES})
    json.dump(meta, open(out_dir / "fusion.json", "w"), indent=2)
    missing = [f for f in svm_files if not (out_dir / f).exists()]
    print(f"fusion.json written: {len(cnn_files)} CNN(s), SVM(s) "
          f"{'MISSING ' + str(missing) if missing else 'found'}")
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
