"""Robustness of CNN, SVM and fused model to corruptions on the held-out set.

Uses the CNN fold models from a CV run (each trained on 80% of the dev set) and an SVM fit on
the whole dev set, so the held-out images are never seen in training.
Usage: python -m src.experiments.robustness --cnn base --weight 0.5
"""

import argparse
import json

import albumentations as A
import cv2
import joblib
import keras
import numpy as np

import config
from src.data import holdout_split, load_images
from src.ensemble import fuse
from src.metrics import summarize
from src.models.cnn import predict_cnn_proba
from src.models.svm import SceneSvm

CORRUPTIONS = {
    "clean": None,
    "gaussian_noise": A.GaussNoise(std_range=(0.12, 0.12), p=1),
    "gaussian_blur": A.GaussianBlur(blur_limit=(7, 7), sigma_limit=(2.5, 2.5), p=1),
    "motion_blur": A.MotionBlur(blur_limit=(9, 9), p=1),
    "dark": A.RandomBrightnessContrast(brightness_limit=(-0.4, -0.4), contrast_limit=0, p=1),
    "bright": A.RandomBrightnessContrast(brightness_limit=(0.4, 0.4), contrast_limit=0, p=1),
    "low_contrast": A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=(-0.5, -0.5), p=1),
    "jpeg_q15": A.ImageCompression(quality_range=(15, 15), p=1),
    "occlusion_25pct": A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(0.5, 0.5),
                                       hole_width_range=(0.5, 0.5), p=1),
    "rotate_20": A.Affine(rotate=(20, 20), border_mode=cv2.BORDER_REFLECT_101, p=1),
    "grayscale": A.ToGray(p=1),
    # weather (stronger than the --extra-aug training settings)
    "fog": A.RandomFog(fog_coef_range=(0.5, 0.5), alpha_coef=0.1, p=1),
    "rain": A.RandomRain(rain_type="heavy", brightness_coefficient=0.8, p=1),
    "shadow": A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(2, 2),
                             shadow_intensity_range=(0.6, 0.6), p=1),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", default="base")
    parser.add_argument("--weight", type=float, default=config.FUSION["cnn_weight"])
    args = parser.parse_args()
    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)

    cnn_dir = config.RESULTS_DIR / f"cnn_{args.cnn}"
    cnns = [keras.models.load_model(p, compile=False) for p in sorted(cnn_dir.glob("cnn_fold*.keras"))]
    cnn_cfg = dict(config.CNN, **json.load(open(cnn_dir / "metrics.json"))["config"])
    svm_path = config.RESULTS_DIR / "svm_dev.joblib"
    if svm_path.exists():
        svm = joblib.load(svm_path)
    else:
        svm = SceneSvm(config.SVM).fit(dev_x, dev_y)
        joblib.dump(svm, svm_path)

    results = {}
    print(f"{'corruption':16s} {'CNN':>7s} {'SVM':>7s} {'fused':>7s}  (weighted F1)")
    for name, transform in CORRUPTIONS.items():
        rng_seed = 0
        x = hold_x if transform is None else np.stack(
            [A.Compose([transform], seed=rng_seed + i)(image=im)["image"] for i, im in enumerate(hold_x)])
        p_cnn = predict_cnn_proba(cnns, x, cnn_cfg)
        p_svm = svm.predict_proba(x)
        p_fused = fuse(p_cnn, p_svm, args.weight)
        row = {k: summarize(hold_y, p.argmax(1)) for k, p in
               (("cnn", p_cnn), ("svm", p_svm), ("fused", p_fused))}
        row["mean_confidence"] = float(p_fused.max(1).mean())
        results[name] = row
        print(f"{name:16s} {row['cnn']['weighted_f1']:7.3f} {row['svm']['weighted_f1']:7.3f} "
              f"{row['fused']['weighted_f1']:7.3f}  conf={row['mean_confidence']:.2f}", flush=True)
    json.dump(results, open(config.RESULTS_DIR / f"robustness_{args.cnn}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
