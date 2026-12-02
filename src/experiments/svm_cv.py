"""5-fold CV of SVM variants on the development set + held-out evaluation.

Features (including augmented copies) are extracted once and cached in results/svm_cache.npz-like
pickles; each fold only refits scaling/PCA/codebook/SVM on its training images.
Usage: python -m src.experiments.svm_cv
"""

import json
import pickle
import time

import numpy as np

import config
from src.data import cv_folds, holdout_split, load_images
from src.metrics import fmt, summarize
from src.models.svm import SceneSvm, concat_features, extract_features, subset_features
from src.preprocessing import augment_training_images

VARIANTS = {
    "hand_fullhog": dict(config.SVM, use_bovw=False, hog_pca=None),
    "hand_hogpca256": dict(config.SVM, use_bovw=False, hog_pca=256),
    "bovw_only": dict(config.SVM, feature_groups=(), use_bovw=True),
    "hand_hogpca256_bovw": dict(config.SVM, use_bovw=True, hog_pca=256),
    "hand_fullhog_bovw": dict(config.SVM, use_bovw=True, hog_pca=None),
}


def cached_features(name, images, cfg):
    path = config.RESULTS_DIR / "svm_cache" / f"{name}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    feats = extract_features(images, cfg)
    print(f"extracted {name}: {len(images)} images in {time.time() - start:.0f}s", flush=True)
    pickle.dump(feats, open(path, "wb"), protocol=4)
    return feats


def main():
    import sys
    only = sys.argv[1:]  # optional list of variant names to run
    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)
    copies = config.SVM["augmentation_copies"]
    aug_x, aug_y = augment_training_images(dev_x, dev_y, copies, seed=config.SEED)
    aug_x, aug_y = aug_x[len(dev_x):], aug_y[len(dev_x):]          # copies only
    aug_src = np.repeat(np.arange(len(dev_x)), copies)              # source image of each copy

    full_cfg = dict(config.SVM, use_bovw=True)
    f_dev = cached_features("dev", dev_x, full_cfg)
    f_aug = cached_features("dev_aug", aug_x, full_cfg)
    f_hold = cached_features("holdout", hold_x, full_cfg)

    def strip(feats, cfg):
        out = {"hand": {g: feats["hand"][g] for g in cfg["feature_groups"]}}
        if cfg["use_bovw"]:
            out["daisy"] = feats["daisy"]
        return out

    out_dir = config.RESULTS_DIR / "svm_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metrics.json"
    summary = json.load(open(path)) if path.exists() else {}
    for name, cfg in VARIANTS.items():
        if only and name not in only:
            continue
        d, a, h = strip(f_dev, cfg), strip(f_aug, cfg), strip(f_hold, cfg)
        oof = np.zeros((len(dev_y), config.NUM_CLASSES))
        hold_probs = []
        start = time.time()
        for tr, va in cv_folds(dev_y):
            aug_idx = np.flatnonzero(np.isin(aug_src, tr))
            train = concat_features(subset_features(d, tr), subset_features(a, aug_idx))
            model = SceneSvm(cfg).fit_features(train, np.concatenate([dev_y[tr], aug_y[aug_idx]]))
            oof[va] = model.predict_proba_features(subset_features(d, va))
            hold_probs.append(model.predict_proba_features(h))
        hold = np.mean(hold_probs, axis=0)
        m_oof, m_hold = summarize(dev_y, oof.argmax(1)), summarize(hold_y, hold.argmax(1))
        print(f"{name:22s} CV {fmt(m_oof)} | holdout {fmt(m_hold)} ({time.time() - start:.0f}s)",
              flush=True)
        np.savez(out_dir / f"{name}.npz", oof=oof, dev_labels=dev_y, holdout=hold,
                 holdout_labels=hold_y)
        summary[name] = {"oof": m_oof, "holdout": m_hold}
    json.dump(summary, open(out_dir / "metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
