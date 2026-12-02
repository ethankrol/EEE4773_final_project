"""Re-score the fold models of a finished cnn_cv run with other test-time views (no retraining).

    python -m src.experiments.tta_eval --tag res224 --tta-scales 1.0 0.8

Loads results/cnn_<tag>/cnn_fold*.keras, predicts each fold's validation images and the
held-out set with flip TTA and with the requested multi-scale views, and writes
probabilities_flip.npz / probabilities_ms.npz next to them (usable with
`src.experiments.fusion --cnn <tag> --variant ms`). Prints a paired comparison on all
out-of-sample images: the views are scored by the same networks, so training randomness cancels.
"""

import argparse
import json
import math

import keras
import numpy as np

import config
from src.data import cv_folds, holdout_split, load_images
from src.metrics import fmt, summarize
from src.models.cnn import predict_cnn_proba


def mcnemar_p(wins, losses):
    """Exact two-sided McNemar test: binomial test of `wins` out of `wins + losses` at p = 0.5."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="res224")
    parser.add_argument("--tta-scales", type=float, nargs="+", default=[1.0, 0.8])
    args = parser.parse_args()
    out = config.RESULTS_DIR / f"cnn_{args.tag}"
    cfg = dict(config.CNN, **json.load(open(out / "metrics.json"))["config"])
    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)
    variants = {"flip": dict(cfg, tta_scales=(1.0,)), "ms": dict(cfg, tta_scales=tuple(args.tta_scales))}
    oof = {v: np.zeros((len(dev_y), config.NUM_CLASSES), np.float32) for v in variants}
    hold = {v: [] for v in variants}
    for k, (_, va) in enumerate(cv_folds(dev_y)):
        model = keras.models.load_model(out / f"cnn_fold{k}.keras", compile=False)
        for name, v_cfg in variants.items():
            oof[name][va] = predict_cnn_proba(model, dev_x[va], v_cfg)
            hold[name].append(predict_cnn_proba(model, hold_x, v_cfg))
        print(f"fold {k + 1} scored", flush=True)
    correct = {}
    for name in variants:
        h = np.mean(hold[name], axis=0)
        np.savez(out / f"probabilities_{name}.npz", oof=oof[name], dev_labels=dev_y,
                 holdout=h, holdout_labels=hold_y)
        print(f"{name:5s} CV {fmt(summarize(dev_y, oof[name].argmax(1)))} | "
              f"holdout {fmt(summarize(hold_y, h.argmax(1)))}")
        correct[name] = np.concatenate([oof[name].argmax(1) == dev_y, h.argmax(1) == hold_y])
    wins = int((correct["ms"] & ~correct["flip"]).sum())
    losses = int((~correct["ms"] & correct["flip"]).sum())
    p = mcnemar_p(wins, losses)
    print(f"multi-scale vs flip on {len(correct['ms'])} images: +{wins} / -{losses} (McNemar p={p:.3f})")


if __name__ == "__main__":
    main()
