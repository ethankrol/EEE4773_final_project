"""Confusion matrices for the CNN, the SVM and the fused model (report figures).

    python -m src.experiments.confusion                       # 224-px CNN, weight from config
    python -m src.experiments.confusion --cnn base --weight 0.55

Uses saved out-of-sample probabilities only (no training):
  CV       out-of-fold predictions on the 501 development images
  held-out fold-ensemble predictions on the 126 held-out images (SVM = bag of 5 fold SVMs,
           as deployed)
Writes results/figures/confusion_<split>.png and results/confusion_<cnn>.json.
"""

import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score  # noqa: E402

import config  # noqa: E402
from src.ensemble import fuse  # noqa: E402

SHORT_NAMES = ["Classroom", "Library", "Cafeteria", "Parking", "Outdoor"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", default="res224")
    parser.add_argument("--svm", default="hand_hogpca256_bovw")
    parser.add_argument("--weight", type=float, default=config.FUSION["cnn_weight"])
    args = parser.parse_args()

    cnn = np.load(config.RESULTS_DIR / f"cnn_{args.cnn}" / "probabilities.npz")
    svm = np.load(config.RESULTS_DIR / "svm_cv" / f"{args.svm}.npz")
    splits = {"cv": ("oof", "dev_labels", "CV out-of-fold (501 images)"),
              "holdout": ("holdout", "holdout_labels", "Held-out (126 images)")}
    fig_dir = config.RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = {"cnn": args.cnn, "svm": args.svm, "cnn_weight": args.weight,
               "class_names": config.CLASS_NAMES}
    for split, (key, label_key, title) in splits.items():
        labels = cnn[label_key]
        probs = {"CNN": cnn[key], "SVM": svm[key],
                 f"Fused (w={args.weight:.2f})": fuse(cnn[key], svm[key], args.weight)}
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        summary[split] = {}
        for ax, (name, p) in zip(axes, probs.items()):
            pred = p.argmax(1)
            cm = confusion_matrix(labels, pred, labels=range(config.NUM_CLASSES))
            wf1 = f1_score(labels, pred, average="weighted")
            ConfusionMatrixDisplay(cm, display_labels=SHORT_NAMES).plot(
                ax=ax, cmap="Blues", colorbar=False, values_format="d")
            ax.set_title(f"{name}\nweighted F1 {wf1:.3f}, accuracy {np.mean(pred == labels):.3f}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True" if ax is axes[0] else "")
            ax.tick_params(axis="x", labelrotation=35)
            summary[split][name] = {"weighted_f1": float(wf1), "confusion_matrix": cm.tolist()}
        fig.suptitle(title)
        fig.tight_layout()
        path = fig_dir / f"confusion_{split}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"saved {path}")
        print(np.array(summary[split][f"Fused (w={args.weight:.2f})"]["confusion_matrix"]))
    json.dump(summary, open(config.RESULTS_DIR / f"confusion_{args.cnn}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
