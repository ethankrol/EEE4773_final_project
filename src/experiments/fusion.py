"""Tune the CNN/SVM fusion weight and the unknown threshold on out-of-fold predictions.

Usage: python -m src.experiments.fusion --cnn base --svm hand_hogpca256_bovw
The held-out set is only used to report the result of the already-chosen weight.
"""

import argparse
import json

import numpy as np

import config
from src.ensemble import fuse, tune_fusion_weight, unknown_threshold
from src.metrics import fmt, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", default="base")
    parser.add_argument("--svm", default="hand_hogpca256_bovw")
    args = parser.parse_args()
    cnn = np.load(config.RESULTS_DIR / f"cnn_{args.cnn}" / "probabilities.npz")
    svm = np.load(config.RESULTS_DIR / "svm_cv" / f"{args.svm}.npz")
    assert (cnn["dev_labels"] == svm["dev_labels"]).all()
    y, hy = cnn["dev_labels"], cnn["holdout_labels"]

    weight, curve = tune_fusion_weight(cnn["oof"], svm["oof"], y)
    fused_oof = fuse(cnn["oof"], svm["oof"], weight)
    fused_hold = fuse(cnn["holdout"], svm["holdout"], weight)
    tau = unknown_threshold(fused_oof)
    rows = {
        "cnn": (summarize(y, cnn["oof"].argmax(1)), summarize(hy, cnn["holdout"].argmax(1))),
        "svm": (summarize(y, svm["oof"].argmax(1)), summarize(hy, svm["holdout"].argmax(1))),
        f"fused(w={weight:.2f})": (summarize(y, fused_oof.argmax(1)),
                                   summarize(hy, fused_hold.argmax(1))),
    }
    for name, (o, h) in rows.items():
        print(f"{name:14s} CV {fmt(o)} | holdout {fmt(h)}")
    print("weight curve (w, OOF wF1):", " ".join(f"{w:.2f}:{f:.3f}" for w, f in curve))
    kept = (fused_hold.max(1) >= tau).mean()
    print(f"unknown threshold tau={tau:.3f} (keeps {kept:.1%} of held-out known images)")
    out = config.RESULTS_DIR / f"fusion_{args.cnn}_{args.svm}.json"
    json.dump({"cnn_weight": weight, "unknown_threshold": tau, "curve": curve,
               "results": {k: {"oof": o, "holdout": h} for k, (o, h) in rows.items()}},
              open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
