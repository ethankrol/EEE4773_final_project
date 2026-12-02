"""Single SVM vs. a bag of cross-validation-fold SVMs at deployment time.

The fusion weight / stacker is tuned on out-of-fold probabilities, and svm_cv reports the
held-out score of the *average of 5 fold SVMs*. The deployed model, however, used to be one
SVM fit on all images, whose Platt-scaled probabilities can be scaled differently. This
experiment measures, on the held-out set, both SVM options alone and fused with the CNN.

    python -m src.experiments.svm_bagging --cnn base --weight 0.55     # 128-px CNN
    python -m src.experiments.svm_bagging --cnn res224                 # 224-px CNN, config weight
"""

import argparse
import json
import time

import numpy as np

import config
from src.data import cv_folds, holdout_split, load_images
from src.ensemble import Stacker, fuse
from src.experiments.svm_cv import cached_features
from src.metrics import summarize
from src.models.svm import SceneSvm, concat_features, subset_features
from src.preprocessing import augment_training_images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", default="base")
    parser.add_argument("--svm", default="hand_hogpca256_bovw")
    parser.add_argument("--weight", type=float, default=config.FUSION["cnn_weight"])
    args = parser.parse_args()

    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)
    copies = config.SVM["augmentation_copies"]
    aug_x, aug_y = augment_training_images(dev_x, dev_y, copies, seed=config.SEED)
    aug_x, aug_y = aug_x[len(dev_x):], aug_y[len(dev_x):]
    aug_src = np.repeat(np.arange(len(dev_x)), copies)
    full_cfg = dict(config.SVM, use_bovw=True)
    f_dev = cached_features("dev", dev_x, full_cfg)
    f_aug = cached_features("dev_aug", aug_x, full_cfg)
    f_hold = cached_features("holdout", hold_x, full_cfg)

    start = time.time()
    single = SceneSvm(config.SVM).fit_features(concat_features(f_dev, f_aug),
                                               np.concatenate([dev_y, aug_y]))
    p_single = single.predict_proba_features(f_hold)
    print(f"single SVM fit ({time.time() - start:.0f}s)", flush=True)

    bag = []
    for tr, _ in cv_folds(dev_y):
        aug_idx = np.flatnonzero(np.isin(aug_src, tr))
        train = concat_features(subset_features(f_dev, tr), subset_features(f_aug, aug_idx))
        model = SceneSvm(config.SVM).fit_features(train, np.concatenate([dev_y[tr], aug_y[aug_idx]]))
        bag.append(model.predict_proba_features(f_hold))
    p_bag = np.mean(bag, axis=0)
    print(f"bagged SVMs fit ({time.time() - start:.0f}s)", flush=True)

    cnn = np.load(config.RESULTS_DIR / f"cnn_{args.cnn}" / "probabilities.npz")
    svm_oof = np.load(config.RESULTS_DIR / "svm_cv" / f"{args.svm}.npz")["oof"]
    stacker = Stacker().fit(cnn["oof"], svm_oof, cnn["dev_labels"])
    results = {}
    linear_name = f"linear{args.weight:g}"
    print(f"{'':22s} {'SVM':>7s} {linear_name:>11s} {'stack':>7s}   mean SVM conf")
    for name, p in (("single_svm", p_single), ("bag_of_5_svms", p_bag)):
        row = {"svm": summarize(hold_y, p.argmax(1)),
               "linear": summarize(hold_y, fuse(cnn["holdout"], p, args.weight).argmax(1)),
               "stack": summarize(hold_y, stacker.predict_proba(cnn["holdout"], p).argmax(1)),
               "mean_confidence": float(p.max(1).mean())}
        results[name] = row
        print(f"{name:22s} {row['svm']['weighted_f1']:7.3f} {row['linear']['weighted_f1']:11.3f} "
              f"{row['stack']['weighted_f1']:7.3f}   {row['mean_confidence']:.3f}")
    json.dump({"cnn": args.cnn, "weight": args.weight, "results": results},
              open(config.RESULTS_DIR / f"svm_bagging_{args.cnn}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
