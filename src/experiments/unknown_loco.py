"""Leave-one-class-out (LOCO) evaluation of unknown (-1) detection for the hard test set.

We have no images of unknown environments, so each known class in turn plays "unknown":
for class c, a CNN and an SVM are trained on the development images of the other 4 classes,
and the 126 held-out images are scored. Held-out images of class c must be rejected (-1),
the others classified. This is the standard open-set protocol of holding out classes
(Scheirer et al., TPAMI 2013; Neal et al., ECCV 2018).

Reported per score (higher = "known"):
  AUROC (known vs unknown), and FPR at 95% TPR (fraction of unknowns accepted when 95% of
  knowns are kept) -- threshold-free comparisons of
    cnn_msp, svm_msp, fused_msp       maximum softmax probability (Hendrycks & Gimpel 2017)
    fused_neg_entropy, fused_margin   other functions of the fused probabilities
    cnn_mahalanobis                   -min class Mahalanobis distance of the CNN's pooled
                                      features, shared Ledoit-Wolf covariance (Lee et al. 2018)
    agreement                         fused_msp, halved when CNN and SVM disagree
  6-class weighted F1 (labels 0-4 and -1) as a function of the keep rate, i.e. the fraction of
  known images whose score is above the threshold. config.FUSION["unknown_keep_rate"] holds
  the selected keep rate; fusion.py converts it into a threshold on the 5-class model.
  The keep-rate thresholds are quantiles of the held-out known scores, so the F1 curve is a
  slightly optimistic estimate; the AUROCs are not affected.

    python -m src.experiments.unknown_loco                 # CNN (100 epochs) + SVM, ~1 h on CPU
    python -m src.experiments.unknown_loco --epochs 60     # faster
    python -m src.experiments.unknown_loco --skip-cnn      # SVM-only scores, ~10 min
    python -m src.experiments.unknown_loco --image-size 128   # CNN input size (CPU: ~3x faster than 224)
Per-class results are saved as they finish, so an interrupted run resumes where it stopped.
"""

import argparse
import json
import time

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, roc_auc_score

import config
from src.data import holdout_split, load_images
from src.ensemble import UNKNOWN, unknown_score
from src.experiments.svm_cv import cached_features
from src.models.svm import SceneSvm, concat_features, subset_features
from src.preprocessing import augment_training_images

KEEP_RATES = np.round(np.arange(0.70, 1.001, 0.025), 3)


def mahalanobis_score(train_feats, train_labels, test_feats):
    """-min_k (x - mu_k)^T S^-1 (x - mu_k) with one shared, shrunk covariance S."""
    classes = np.unique(train_labels)
    means = np.stack([train_feats[train_labels == k].mean(0) for k in classes])
    centred = train_feats - means[np.searchsorted(classes, train_labels)]
    precision = LedoitWolf().fit(centred).precision_
    d = [np.einsum("ij,jk,ik->i", test_feats - m, precision, test_feats - m) for m in means]
    return -np.min(d, axis=0)


def run_class(c, args, dev_x, dev_y, hold_x, svm_feats, out):
    path = out / f"class{c}.npz"
    if path.exists():
        return dict(np.load(path))
    keep = dev_y != c
    known = [k for k in range(config.NUM_CLASSES) if k != c]
    to_local = {k: i for i, k in enumerate(known)}
    y_local = np.array([to_local[k] for k in dev_y[keep]])
    result = {"known_classes": np.array(known)}
    start = time.time()

    f_dev, f_aug, aug_src, aug_y, f_hold = svm_feats
    idx = np.flatnonzero(keep)
    aug_idx = np.flatnonzero(np.isin(aug_src, idx))
    train = concat_features(subset_features(f_dev, idx), subset_features(f_aug, aug_idx))
    svm = SceneSvm(config.SVM).fit_features(
        train, np.concatenate([y_local, [to_local[k] for k in aug_y[aug_idx]]]))
    result["svm"] = svm.predict_proba_features(f_hold)

    if not args.skip_cnn:
        import keras
        from src.models.cnn import penultimate_model, predict_cnn_proba, resize_batch, train_cnn

        cfg = dict(config.CNN, epochs=args.epochs, image_size=args.image_size)
        model, _ = train_cnn(dev_x[keep], y_local, cfg, seed=c, verbose=0)
        # the model has 5 outputs; only the 4 trained classes carry probability mass
        p = predict_cnn_proba(model, hold_x, cfg)[:, :len(known)]
        result["cnn"] = p / p.sum(1, keepdims=True)
        features = penultimate_model(model)
        f_train = features.predict(resize_batch(dev_x[keep], cfg["image_size"]), verbose=0)
        f_test = features.predict(resize_batch(hold_x, cfg["image_size"]), verbose=0)
        result["mahalanobis"] = mahalanobis_score(f_train, y_local, f_test)
        keras.backend.clear_session()
    np.savez(path, **result)
    print(f"[class {c} = {config.CLASS_NAMES[c]} as unknown] done ({time.time() - start:.0f}s)",
          flush=True)
    return result


def scores_for(r):
    """All unknown scores (higher = known) available for one LOCO result."""
    s = {"svm_msp": r["svm"].max(1)}
    if "cnn" in r:
        fused = 0.5 * r["cnn"] + 0.5 * r["svm"]
        s.update({
            "cnn_msp": r["cnn"].max(1),
            "fused_msp": unknown_score(fused, "msp"),
            "fused_neg_entropy": unknown_score(fused, "neg_entropy"),
            "fused_margin": unknown_score(fused, "margin"),
            "cnn_mahalanobis": r["mahalanobis"],
            "agreement": fused.max(1) * np.where(r["cnn"].argmax(1) == r["svm"].argmax(1), 1, 0.5),
        })
        s["_proba"] = fused
    else:
        s["_proba"] = r["svm"]
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--skip-cnn", action="store_true")
    parser.add_argument("--image-size", type=int, default=config.CNN["image_size"])
    parser.add_argument("--tag", default="loco")
    args = parser.parse_args()
    out = config.RESULTS_DIR / f"unknown_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)
    copies = config.SVM["augmentation_copies"]
    aug_x, aug_y = augment_training_images(dev_x, dev_y, copies, seed=config.SEED)
    aug_x, aug_y = aug_x[len(dev_x):], aug_y[len(dev_x):]
    aug_src = np.repeat(np.arange(len(dev_x)), copies)
    full_cfg = dict(config.SVM, use_bovw=True)
    svm_feats = (cached_features("dev", dev_x, full_cfg), cached_features("dev_aug", aug_x, full_cfg),
                 aug_src, aug_y, cached_features("holdout", hold_x, full_cfg))

    auroc, fpr95, f1_curves = {}, {}, {}
    for c in range(config.NUM_CLASSES):
        r = run_class(c, args, dev_x, dev_y, hold_x, svm_feats, out)
        is_known = hold_y != c
        known = r["known_classes"]
        truth = np.where(is_known, hold_y, UNKNOWN)
        scores = scores_for(r)
        proba = scores.pop("_proba")
        base_pred = known[proba.argmax(1)]
        for name, s in scores.items():
            auroc.setdefault(name, []).append(roc_auc_score(is_known, s))
            tau = np.quantile(s[is_known], 0.05)
            fpr95.setdefault(name, []).append(float((s[~is_known] >= tau).mean()))
            curve = []
            for rate in KEEP_RATES:
                tau = np.quantile(s[is_known], 1 - rate) if rate < 1 else -np.inf
                pred = np.where(s >= tau, base_pred, UNKNOWN)
                curve.append(f1_score(truth, pred, average="weighted"))
            f1_curves.setdefault(name, []).append(curve)

    print(f"\n{'score':20s} {'AUROC':>7s} {'FPR@95':>7s}  per-class AUROC "
          f"({', '.join(n.split()[0] for n in config.CLASS_NAMES)})")
    summary = {}
    for name in auroc:
        mean_curve = np.mean(f1_curves[name], axis=0)
        best = int(np.argmax(mean_curve))
        summary[name] = {"auroc": float(np.mean(auroc[name])), "auroc_per_class": auroc[name],
                         "fpr_at_95tpr": float(np.mean(fpr95[name])),
                         "f1_by_keep_rate": dict(zip(KEEP_RATES.tolist(), mean_curve.tolist())),
                         "best_keep_rate": float(KEEP_RATES[best]),
                         "best_f1": float(mean_curve[best])}
        print(f"{name:20s} {np.mean(auroc[name]):7.3f} {np.mean(fpr95[name]):7.3f}  "
              + " ".join(f"{a:.2f}" for a in auroc[name]))
    print(f"\n6-class weighted F1 (mean over left-out classes) by keep rate:")
    print(f"{'score':20s} " + " ".join(f"{r:>6.3f}" for r in KEEP_RATES))
    for name, s in summary.items():
        print(f"{name:20s} " + " ".join(f"{v:6.3f}" for v in s["f1_by_keep_rate"].values())
              + f"   best keep={s['best_keep_rate']}")
    json.dump({"epochs": args.epochs, "image_size": args.image_size, "skip_cnn": args.skip_cnn,
               "scores": summary},
              open(out / "summary.json", "w"), indent=2)
    print("\nkeep rate 1.000 = never predict -1")


if __name__ == "__main__":
    main()
