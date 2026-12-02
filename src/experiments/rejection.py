"""Keep rate of the unknown (-1) rule vs. wrongly rejected corrupted known images.

    python -m src.experiments.rejection --cnn swa --variant swa_flip

The hard test set mixes unknown scenes with corrupted images of the five known classes. A
stricter rule (lower keep rate rho) catches more unknowns but also labels more corrupted known
images -1. For each rho, the threshold is set on the fused out-of-fold scores (as fusion.py
does), and the CNN fold models of a cnn_cv run plus the SVM bag score the held-out images under
every corruption of src.experiments.robustness, after the configured lighting normalization.

Reported per rho:
  reject_clean / reject_corrupted   fraction of known images labelled -1
  f1_corrupted                      weighted F1 (labels 0-4 and -1) on corrupted known images
  f1_loco                           6-class F1 with simulated unknowns (src.experiments.unknown_loco)
  combined                          mean of f1_corrupted and f1_loco, i.e. a hard set that is half
                                    corrupted known images and half the leave-one-class-out case
"""

import argparse
import json

import albumentations as A
import keras
import numpy as np
from sklearn.metrics import f1_score

import config
from src.data import holdout_split, load_images
from src.ensemble import UNKNOWN, fuse, unknown_score
from src.experiments.lighting import load_svms
from src.experiments.robustness import CORRUPTIONS
from src.lighting import normalize_lighting
from src.models.cnn import predict_cnn_proba
from src.models.svm import extract_features

KEEP_RATES = (0.80, 0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", default="swa", help="cnn_cv tag whose fold models to use")
    parser.add_argument("--variant", default="swa_flip",
                        help="probabilities_<variant>.npz matching the saved fold models")
    parser.add_argument("--svm", default="hand_hogpca256_bovw")
    parser.add_argument("--weight", type=float, default=config.FUSION["cnn_weight"])
    parser.add_argument("--score", default=config.FUSION["unknown_score"])
    parser.add_argument("--lighting", default=config.LIGHTING["mode"])
    args = parser.parse_args()

    cnn_dir = config.RESULTS_DIR / f"cnn_{args.cnn}"
    oof_cnn = np.load(cnn_dir / f"probabilities_{args.variant}.npz")["oof"]
    oof_svm = np.load(config.RESULTS_DIR / "svm_cv" / f"{args.svm}.npz")["oof"]
    oof_scores = unknown_score(fuse(oof_cnn, oof_svm, args.weight), args.score)
    taus = {rho: (float(np.quantile(oof_scores, 1 - rho)) if rho < 1 else -np.inf)
            for rho in KEEP_RATES}

    loco = json.load(open(config.RESULTS_DIR / "unknown_loco" / "summary.json"))
    loco_curve = {float(k): v for k, v in
                  loco["scores"][f"fused_{args.score}"]["f1_by_keep_rate"].items()}

    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)
    cnn_cfg = dict(config.CNN, **json.load(open(cnn_dir / "metrics.json"))["config"])
    cnn_cfg["tta_scales"] = (1.0,)
    cnns = [keras.models.load_model(p, compile=False) for p in sorted(cnn_dir.glob("cnn_fold*.keras"))]
    svms = load_svms(dev_x, dev_y)

    scored = {}
    for name, transform in CORRUPTIONS.items():
        x = hold_x if transform is None else np.stack(
            [A.Compose([transform], seed=i)(image=im)["image"] for i, im in enumerate(hold_x)])
        x = normalize_lighting(x, args.lighting)
        feats = extract_features(x, svms[0].cfg)
        p_svm = np.mean([m.predict_proba_features(feats) for m in svms], axis=0)
        p = fuse(predict_cnn_proba(cnns, x, cnn_cfg), p_svm, args.weight)
        scored[name] = (p.argmax(1), unknown_score(p, args.score))
        print(f"scored {name}", flush=True)

    corrupted = [n for n in CORRUPTIONS if n != "clean"]
    rows = {}
    print(f"\n{'rho':>6s} {'tau':>8s} {'rej_clean':>9s} {'rej_corr':>8s} {'f1_clean':>8s} "
          f"{'f1_corr':>8s} {'f1_loco':>8s} {'combined':>8s}")
    for rho, tau in taus.items():
        rej, f1 = {}, {}
        for name, (pred, score) in scored.items():
            out = np.where(score >= tau, pred, UNKNOWN)
            rej[name] = float((out == UNKNOWN).mean())
            f1[name] = float(f1_score(hold_y, out, average="weighted"))
        loco_f1 = loco_curve[min(loco_curve, key=lambda k: abs(k - rho))]
        f1_corr = float(np.mean([f1[n] for n in corrupted]))
        rows[rho] = {"tau": tau, "reject_clean": rej["clean"],
                     "reject_corrupted": float(np.mean([rej[n] for n in corrupted])),
                     "reject_by_corruption": rej, "f1_clean": f1["clean"], "f1_corrupted": f1_corr,
                     "f1_loco": loco_f1, "combined": (f1_corr + loco_f1) / 2}
        r = rows[rho]
        print(f"{rho:6.3f} {tau:8.3f} {r['reject_clean']:9.3f} {r['reject_corrupted']:8.3f} "
              f"{r['f1_clean']:8.3f} {r['f1_corrupted']:8.3f} {r['f1_loco']:8.3f} {r['combined']:8.3f}")
    best = max(rows, key=lambda k: rows[k]["combined"])
    print(f"\nhighest combined F1 at rho={best}")
    print("\nfraction of known images labelled -1, by corruption:")
    print(f"{'corruption':16s} " + " ".join(f"{rho:>6.3f}" for rho in rows))
    for name in CORRUPTIONS:
        print(f"{name:16s} " + " ".join(f"{rows[rho]['reject_by_corruption'][name]:6.3f}" for rho in rows))
    json.dump({"args": vars(args), "rows": {str(k): v for k, v in rows.items()}, "best_keep_rate": best},
              open(config.RESULTS_DIR / f"rejection_{args.cnn}.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
