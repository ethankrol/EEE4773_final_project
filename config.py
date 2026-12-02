"""Central configuration for training and testing. Edit values here, not in the code."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "data_train.npy"
LABELS_PATH = PROJECT_ROOT / "data" / "labels_train.npy"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

CLASS_NAMES = ["Classroom", "Library", "Cafeteria", "Parking Area", "Outdoor Campus Area"]
NUM_CLASSES = len(CLASS_NAMES)
RAW_IMAGE_SIZE = 224          # images are stored flattened as 224 x 224 x 3 uint8
SEED = 33541943               # same split seed as the classical-CV notebooks
HOLDOUT_SIZE = 0.20           # fraction kept as an internal held-out test set
CV_FOLDS = 5

# ---- From-scratch CNN -------------------------------------------------------
CNN = {
    "image_size": 224,                # network input resolution
    "widths": (32, 64, 128, 256),     # filters per residual stage
    "blocks_per_stage": 2,
    "dropout": 0.3,
    "epochs": 150,
    "batch_size": 32,
    "learning_rate": 2e-3,
    "weight_decay": 5e-4,
    "warmup_epochs": 5,
    "label_smoothing": 0.1,
    "mix_prob": 0.5,                  # probability a batch gets MixUp or CutMix
    "mixup_alpha": 0.2,
    "cutmix_alpha": 1.0,
    "cutmix_share": 0.5,              # fraction of mixed batches that use CutMix (rest MixUp)
    "crop_min_scale": 0.35,           # smallest RandomResizedCrop area (fraction of the image)
    "ensemble_size": 5,               # number of CNNs trained for the final model
    "tta": True,                      # average predictions over original + flipped image
    "tta_scales": (1.0,),             # central-crop fractions viewed at test time, e.g. (1.0, 0.8)
    "swa": False,                     # average weights over the last epochs (+ BN recalibration)
    "swa_start": 0.75,                # ... starting at this fraction of training
    "extra_aug": False,               # + weather (fog/rain/snow/shadow/flare) and strong lighting
    "workers": int(os.environ.get("SLURM_CPUS_PER_TASK", 4)),  # augmentation threads
}

# ---- Handcrafted-feature SVM -------------------------------------------------
SVM = {
    "feature_groups": ("lbp", "hsv", "hog"),
    "feature_options": {"lbp_grid": (4, 4), "color_grid": (4, 4)},
    "augmentation_copies": 5,
    "C": 10.0,
    "gamma_multiplier": 1.0,          # times sklearn's gamma="scale"
    "use_bovw": True,                 # add dense-DAISY bag-of-visual-words features
    "bovw_weight": 1.0,               # weight of the chi2 BoVW kernel vs the RBF kernel
    "hog_pca": 256,                   # PCA dims for HOG (None = full 26k-dim HOG)
    "bag_size": 5,                    # >1: average this many SVMs, each fit on k-1 of k folds
    "bovw": {"codebook_size": 200, "pyramid_levels": (1, 2, 4), "step": 8,
             "radius": 15, "image_size": 160, "descriptors_per_image": 300},
}

# ---- Test-time lighting normalization (src/lighting.py) ---------------------
# Statistics of the training images' luminance (src.lighting.lighting_stats on all 627 images).
LIGHTING = {
    "mode": "auto",                   # "none", "gamma", "stretch", "both" or "auto"
    "hard_only": True,                # normalize only with --hard (easy-set predictions unchanged)
    "mean_median": 0.449, "mean_range": (0.341, 0.555),   # mean luminance: median, 5-95%
    "std_median": 0.219, "std_range": (0.167, 0.269),     # luminance std: median, 5-95%
}

# ---- Fusion and unknown detection -------------------------------------------
# `python -m src.experiments.fusion` picks these on out-of-fold predictions and writes them to
# SELECTED_FUSION; train.py --finalize copies that file into models/fusion.json. The values
# below are only used when the file does not exist.
SELECTED_FUSION = RESULTS_DIR / "fusion_selected.json"
FUSION = {
    "rule": "linear",                 # "linear" (one CNN weight) or "stack" (logistic regression)
    "stack_C": 0.1,                   # L2 strength of the stacker (smaller = stronger)
    "cnn_weight": 0.75,               # linear rule: weight of the CNN probabilities
    "unknown_score": "neg_entropy",   # "msp", "neg_entropy" or "margin" (chosen by unknown_loco)
    "unknown_threshold": -1.2326,     # predict -1 below this score (hard set only)
    "unknown_keep_rate": 0.925,       # threshold keeps this fraction of known images (rejection)
}
