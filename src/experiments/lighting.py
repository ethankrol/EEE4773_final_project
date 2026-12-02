"""Does test-time lighting normalization (src/lighting.py) help under corruptions?

    python -m src.experiments.lighting --cnn swa            # 128-px fold models (CPU, ~15 min)
    python -m src.experiments.lighting --cnn res224         # 224-px fold models (GPU)

For every corruption of src.experiments.robustness and every lighting mode, the same CNN fold
models and the same SVM (fit on the development set) score the corrupted, then normalized,
held-out images. Fusion is the linear rule with config.FUSION["cnn_weight"] unless --weight is
given. Scores are reported per corruption and as the mean over all corruptions, alongside the
clean score. The last table is the fraction of these (all known-class) images that the selected
unknown rule (config.SELECTED_FUSION: score and threshold) would label -1.
"""

import argparse
import json

import albumentations as A
import joblib
import keras
import numpy as np

import config
from src.data import holdout_split, load_images
from src.ensemble import fuse, unknown_score
from src.experiments.robustness import CORRUPTIONS
from src.lighting import normalize_lighting
from src.metrics import summarize
from src.models.cnn import predict_cnn_proba
from src.models.svm import SceneSvm, extract_features, fit_svm_bag

MODES = ("none", "gamma", "stretch", "both", "auto")


def load_svms(dev_x, dev_y):
    bag = config.SVM["bag_size"]
    path = config.RESULTS_DIR / ("svm_dev.joblib" if bag <= 1 else f"svm_dev_bag{bag}.joblib")
    if path.exists():
        svms = joblib.load(path)
    else:
        svms = fit_svm_bag(dev_x, dev_y, config.SVM, bag) if bag > 1 else SceneSvm(config.SVM).fit(dev_x, dev_y)
        joblib.dump(svms, path)
    return svms if isinstance(svms, list) else [svms]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", default="swa", help="cnn_cv tag whose fold models to use")
    parser.add_argument("--weight", type=float, default=config.FUSION["cnn_weight"])
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    args = parser.parse_args()

    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)
    cnn_dir = config.RESULTS_DIR / f"cnn_{args.cnn}"
    cnn_cfg = dict(config.CNN, **json.load(open(cnn_dir / "metrics.json"))["config"])
    cnn_cfg["tta_scales"] = (1.0,)
    cnns = [keras.models.load_model(p, compile=False) for p in sorted(cnn_dir.glob("cnn_fold*.keras"))]
    svms = load_svms(dev_x, dev_y)
    print(f"{len(cnns)} CNN fold models ({cnn_cfg['image_size']} px), {len(svms)} SVM(s), "
          f"fusion w={args.weight}", flush=True)

    selected = json.load(open(config.SELECTED_FUSION)) if config.SELECTED_FUSION.exists() else {}
    kind = selected.get("unknown_score", config.FUSION["unknown_score"])
    tau = selected.get("unknown_threshold", config.FUSION["unknown_threshold"])

    results = {}
    for name, transform in CORRUPTIONS.items():
        x = hold_x if transform is None else np.stack(
            [A.Compose([transform], seed=i)(image=im)["image"] for i, im in enumerate(hold_x)])
        results[name] = {}
        for mode in args.modes:
            xn = normalize_lighting(x, mode)
            p_cnn = predict_cnn_proba(cnns, xn, cnn_cfg)
            feats = extract_features(xn, svms[0].cfg)
            p_svm = np.mean([m.predict_proba_features(feats) for m in svms], axis=0)
            p_fused = fuse(p_cnn, p_svm, args.weight)
            results[name][mode] = {
                "cnn": summarize(hold_y, p_cnn.argmax(1))["weighted_f1"],
                "svm": summarize(hold_y, p_svm.argmax(1))["weighted_f1"],
                "fused": summarize(hold_y, p_fused.argmax(1))["weighted_f1"],
                "rejected": float((unknown_score(p_fused, kind) < tau).mean())}
        print(f"{name:16s} " + "  ".join(f"{m}={results[name][m]['fused']:.3f}" for m in args.modes),
              flush=True)

    titles = {"fused": "fused weighted F1", "cnn": "cnn weighted F1", "svm": "svm weighted F1",
              "rejected": f"fraction of known images labelled -1 ({kind} < {tau:.3f})"}
    for model in ("fused", "cnn", "svm", "rejected"):
        print(f"\n{titles[model]} by lighting mode")
        print(f"{'corruption':16s} " + " ".join(f"{m:>8s}" for m in args.modes))
        for name in CORRUPTIONS:
            print(f"{name:16s} " + " ".join(f"{results[name][m][model]:8.3f}" for m in args.modes))
        corrupted = [n for n in CORRUPTIONS if n != "clean"]
        print(f"{'mean corrupted':16s} " + " ".join(
            f"{np.mean([results[n][m][model] for n in corrupted]):8.3f}" for m in args.modes))
    json.dump({"cnn": args.cnn, "weight": args.weight, "unknown_score": kind,
               "unknown_threshold": tau, "results": results},
              open(config.RESULTS_DIR / f"lighting_{args.cnn}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
