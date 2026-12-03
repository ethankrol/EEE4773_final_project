"""Report figure + table: fusion-weight grid search and final model comparison.

    python -m src.experiments.plot_fusion

Uses saved out-of-sample probabilities only (no training). The SVM is the bag of 5 fold SVMs
(results/svm_cv/<svm>.npz), as deployed. Writes results/figures/fusion_grid.png and
results/fusion_comparison.json.
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, log_loss  # noqa: E402

import config  # noqa: E402
from src.ensemble import fuse  # noqa: E402

SVM = "hand_hogpca256_bovw"
FINAL, FINAL_W = "e300aug", 0.75   # 224 px, 300 epochs + weather/lighting augmentation
GRID = np.round(np.linspace(0, 1, 21), 2)

# reference palette (dataviz skill): categorical slots 1-2, blue sequential ramp, text inks
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRIDC, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def wf1(y, p):
    return f1_score(y, p.argmax(1), average="weighted")


def main():
    svm = np.load(config.RESULTS_DIR / "svm_cv" / f"{SVM}.npz")
    y, hy = svm["dev_labels"], svm["holdout_labels"]
    c = np.load(config.RESULTS_DIR / f"cnn_{FINAL}" / "probabilities.npz")
    cv = np.array([wf1(y, fuse(c["oof"], svm["oof"], w)) for w in GRID])
    ho = np.array([wf1(hy, fuse(c["holdout"], svm["holdout"], w)) for w in GRID])
    # per-fold scores: each fold's ~100 validation images (same folds for CNN and SVM)
    folds = [np.load(config.RESULTS_DIR / f"cnn_{FINAL}" / f"fold{k}.npz")["val_idx"]
             for k in range(config.CV_FOLDS)]
    per_fold = np.array([[wf1(y[v], fuse(c["oof"][v], svm["oof"][v], w)) for w in GRID]
                         for v in folds])

    # ---- comparison table for the final CNN recipe
    rows = {"CNN only": (c["oof"], c["holdout"]), "SVM only (bag of 5)": (svm["oof"], svm["holdout"]),
            f"Fused (w = {FINAL_W})": (fuse(c["oof"], svm["oof"], FINAL_W),
                                       fuse(c["holdout"], svm["holdout"], FINAL_W))}
    table = {}
    for name, (po, ph) in rows.items():
        table[name] = {split: {"weighted_f1": wf1(t, p), "accuracy": accuracy_score(t, p.argmax(1)),
                               "log_loss": log_loss(t, np.clip(p, 1e-7, 1), labels=range(5))}
                       for split, t, p in (("cv", y, po), ("holdout", hy, ph))}
    print(f"{'model':24s} {'CV wF1':>7s} {'CV acc':>7s} {'CV loss':>8s} | {'HO wF1':>7s} {'HO acc':>7s}")
    for name, r in table.items():
        print(f"{name:24s} {r['cv']['weighted_f1']:7.3f} {r['cv']['accuracy']:7.3f} "
              f"{r['cv']['log_loss']:8.3f} | {r['holdout']['weighted_f1']:7.3f} "
              f"{r['holdout']['accuracy']:7.3f}")

    # ---- figure: (a) weight curve, (b) heatmap of the same search per CV fold
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.3]})
    a.plot(GRID, cv, color=BLUE, lw=2, marker="o", ms=3.5, label="CV (501, out-of-fold)")
    a.plot(GRID, ho, color=ORANGE, lw=2, ls="--", marker="s", ms=3.5, label="Held-out (126)")
    k = int(np.argmin(np.abs(GRID - FINAL_W)))
    a.axvline(FINAL_W, color=AXIS, lw=1, zorder=0)
    a.annotate(f"chosen w = {FINAL_W}\nCV {cv[k]:.3f}", (FINAL_W, cv[k]),
               xytext=(0.30, 0.80), fontsize=7, color=INK,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0\n(SVM only)", "0.25", "0.5", "0.75", "1\n(CNN only)"])
    a.set_xlabel("CNN weight w")
    a.set_ylabel("Weighted F1")
    a.set_title("(a) Fusion-weight grid search", fontsize=8.5, color=INK)
    a.grid(axis="y", color=GRIDC, lw=0.6)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
    a.set_xlim(-0.03, 1.03)
    a.legend(frameon=False, fontsize=7, loc="lower center")

    cols = np.array([0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0])
    idx = [int(np.argmin(np.abs(GRID - w))) for w in cols]
    sub = np.vstack([cv, ho])[:, idx]
    row_names = ["CV\n(501 images)", "Held-out\n(126 images)"]
    im = b.imshow(sub, cmap=SEQ, aspect="auto", vmin=sub.min(), vmax=sub.max())
    for r in range(sub.shape[0]):
        best = int(np.argmax(sub[r]))
        for cc in range(sub.shape[1]):
            v = sub[r, cc]
            dark = (v - sub.min()) / (sub.max() - sub.min()) > 0.55
            b.text(cc, r, f"{v:.3f}".lstrip("0"), ha="center", va="center", fontsize=7.5,
                   color="#ffffff" if dark else INK, fontweight="bold" if cc == best else "normal")
    b.set_xticks(range(len(cols)), ["0\n(SVM)" if w == 0 else "1\n(CNN)" if w == 1 else f"{w:g}"
                                    for w in cols], fontsize=7)
    b.set_yticks(range(len(row_names)), row_names, fontsize=7.5)
    b.set_ylabel("Evaluation set")
    ci = list(cols).index(FINAL_W)
    b.add_patch(plt.Rectangle((ci - 0.5, -0.5), 1, len(row_names), fill=False, ec=ORANGE, lw=2.5, zorder=5, clip_on=False))
    b.set_xlabel("CNN weight w")
    b.set_title(f"(b) Weighted F1 by weight (box = chosen w = {FINAL_W})", fontsize=8.5, color=INK)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    b.set_yticks(np.arange(-0.5, len(row_names)), minor=True)
    b.grid(which="minor", color="#ffffff", lw=2)
    b.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=b, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    out = config.RESULTS_DIR / "figures" / "fusion_grid.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
    print(f"saved {out}")

    json.dump({"grid": GRID.tolist(), "cnn": FINAL, "cv": cv.tolist(), "holdout": ho.tolist(),
               "per_fold": per_fold.tolist(),
               "final": {"cnn": FINAL, "cnn_weight": FINAL_W, "table": table}},
              open(config.RESULTS_DIR / "fusion_comparison.json", "w"), indent=2)


if __name__ == "__main__":
    main()
