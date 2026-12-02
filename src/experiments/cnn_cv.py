"""5-fold CV of the from-scratch CNN on the development set + held-out evaluation.

    python -m src.experiments.cnn_cv --tag base                 # all folds sequentially
    python -m src.experiments.cnn_cv --tag base --fold 2        # one fold (SLURM array job)
    python -m src.experiments.cnn_cv --tag base --merge         # combine finished folds

Ablation flags (each run needs its own --tag):
    --epochs N  --image-size N  --mix-prob P  --label-smoothing S  --no-aug  --no-tta  --extra-aug

Saves out-of-fold probabilities (for fusion tuning) and fold-ensemble held-out probabilities.
"""

import argparse
import json
import time

import numpy as np

import config
from src.data import cv_folds, holdout_split, load_images
from src.metrics import fmt, summarize


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="base")
    parser.add_argument("--epochs", type=int, default=config.CNN["epochs"])
    parser.add_argument("--image-size", type=int, default=config.CNN["image_size"])
    parser.add_argument("--mix-prob", type=float, default=config.CNN["mix_prob"])
    parser.add_argument("--label-smoothing", type=float, default=config.CNN["label_smoothing"])
    parser.add_argument("--no-aug", action="store_true", help="resize only, no augmentation")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--extra-aug", action="store_true",
                        help="add weather + strong lighting augmentation (all classes)")
    parser.add_argument("--fold", type=int, help="run only this fold (0-based)")
    parser.add_argument("--merge", action="store_true", help="merge saved per-fold results")
    return parser.parse_args()


def run_fold(k, cfg, out, dev_x, dev_y, hold_x, no_aug=False):
    import src.models.cnn as cnn

    if no_aug:
        import albumentations as A
        cnn.make_train_augmentation = lambda size, extra=False: A.Compose([A.Resize(size, size)])
    tr, va = cv_folds(dev_y)[k]
    start = time.time()
    model, history = cnn.train_cnn(dev_x[tr], dev_y[tr], cfg, seed=k,
                                   val_images=dev_x[va], val_labels=dev_y[va], verbose=2)
    oof = cnn.predict_cnn_proba(model, dev_x[va], cfg)
    hold = cnn.predict_cnn_proba(model, hold_x, cfg)
    m = summarize(dev_y[va], oof.argmax(1))
    print(f"[fold {k + 1}] {fmt(m)}  ({time.time() - start:.0f}s)", flush=True)
    model.save(out / f"cnn_fold{k}.keras")
    np.savez(out / f"fold{k}.npz", val_idx=va, oof=oof, holdout=hold)
    json.dump({key: [float(v) for v in vals] for key, vals in history.items()},
              open(out / f"history_fold{k}.json", "w"))


def merge(cfg, out, dev_y, hold_y):
    oof = np.zeros((len(dev_y), config.NUM_CLASSES), dtype=np.float32)
    hold_probs, fold_metrics, done = [], [], []
    for k in range(config.CV_FOLDS):
        path = out / f"fold{k}.npz"
        if not path.exists():
            print(f"fold {k} missing, skipped")
            continue
        f = np.load(path)
        oof[f["val_idx"]] = f["oof"]
        hold_probs.append(f["holdout"])
        done.append(f["val_idx"])
        fold_metrics.append(summarize(dev_y[f["val_idx"]], f["oof"].argmax(1)))
    if not done:
        raise SystemExit(f"no finished folds in {out}")
    done = np.concatenate(done)
    oof_metrics = summarize(dev_y[done], oof[done].argmax(1))
    hold_proba = np.mean(hold_probs, axis=0)
    hold_metrics = summarize(hold_y, hold_proba.argmax(1))
    print(f"CV (out-of-fold, {len(hold_probs)} folds): {fmt(oof_metrics)}")
    print(f"Held-out (fold ensemble): {fmt(hold_metrics)}")
    np.savez(out / "probabilities.npz", oof=oof, dev_labels=dev_y,
             holdout=hold_proba, holdout_labels=hold_y)
    json.dump({"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
               "folds": fold_metrics, "oof": oof_metrics, "holdout": hold_metrics},
              open(out / "metrics.json", "w"), indent=2)


def main():
    args = parse_args()
    cfg = dict(config.CNN, epochs=args.epochs, image_size=args.image_size,
               mix_prob=args.mix_prob, label_smoothing=args.label_smoothing,
               tta=not args.no_tta, extra_aug=args.extra_aug or config.CNN["extra_aug"])
    out = config.RESULTS_DIR / f"cnn_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)

    if not args.merge:
        folds = [args.fold] if args.fold is not None else range(config.CV_FOLDS)
        for k in folds:
            run_fold(k, cfg, out, dev_x, dev_y, hold_x, no_aug=args.no_aug)
    if args.merge or args.fold is None:
        merge(cfg, out, dev_y, hold_y)


if __name__ == "__main__":
    main()
