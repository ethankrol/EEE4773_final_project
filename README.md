# EEE4773 Campus Scene Classification

Classifies campus images into five scenes: 0 Classroom, 1 Library, 2 Cafeteria,
3 Parking Area, 4 Outdoor Campus Area. With `--hard`, it can also answer -1 (unknown).
Everything is trained from scratch on the provided data, with no pretrained weights.

The final model averages the probabilities of two very different models:

1. **From-scratch residual CNN ensemble** (Keras). A small ResNet with BatchNorm and global
   average pooling, full 224×224 input, heavy augmentation, MixUp/CutMix, label smoothing,
   AdamW with a cosine schedule, and flip test-time augmentation.
2. **Handcrafted-feature SVM**. Spatial LBP + HSV histograms + HOG (RBF kernel), plus a dense-DAISY
   bag-of-visual-words spatial pyramid (chi-squared kernel), with Platt-scaled probabilities.

The two models are combined by a weighted average of their probabilities (CNN weight 0.75,
chosen on out-of-fold predictions). The SVM is deployed as a bag of 5 SVMs, each fit on 4/5 of
the data, so its probabilities match those the weight was tuned on. For the hard set, images
are first lighting-normalized, and images whose confidence (negative entropy of the fused
probabilities) falls below a threshold chosen by cross-validation are labelled -1; the score and
keep rate are evaluated by leave-one-class-out experiments (below).

## Quick start

```bash
conda env create -f environment.yml        # or: pip install -r requirements.txt
conda activate campus-scenes

python test.py --data data/data_train.npy --labels data/labels_train.npy          # easy set
python test.py --data path/to/hard.npy   --labels path/to/hard_labels.npy --hard  # allows -1
python train.py                                                                   # retrain from scratch
```

`test.py` loads the saved models in `models/`. It prints the **weighted F1-score** and writes
`predictions.csv` with one row per image: `index,predicted_label,confidence`. From Python:

```python
from test import test
labels, confidences, weighted_f1 = test("data.npy", "labels.npy", hard=False)

from train import train
train("data/data_train.npy", "data/labels_train.npy", out_dir="models")
```

Input data must have the training-set format: N images of 224×224×3 uint8, stored either flat
(N × 150528) or as (N, 224, 224, 3). Float images in [0, 1] are also accepted.

## Configuration

All settings are in `config.py`: data paths, CNN architecture and training settings, SVM features,
fusion weight, and unknown threshold. Training at 224 px is meant for a GPU (see hpc/); at 128 px (`CNN["image_size"]`) it takes about 2.5 h on an 8-core laptop CPU.

## Packages

Python 3.11, numpy, scipy, scikit-learn, scikit-image, pandas, matplotlib, joblib, tqdm,
tensorflow 2.21 / keras 3.12, albumentations 2.0, opencv-python-headless. Exact versions are in
`environment.yml`.

## Repository layout

```text
train.py, test.py, config.py      required entry points + all settings
models/                           saved final models (CNN ensemble, SVM, fusion.json)
src/
  data.py                         loading, held-out split, CV folds
  metrics.py                      weighted/macro F1, accuracy, confusion matrix
  ensemble.py                     fusion, confidence, unknown rejection, SceneClassifier
  models/cnn.py                   residual CNN, augmentation, MixUp/CutMix, training, TTA
  models/svm.py                   multiple-kernel SVM (RBF handcrafted + chi2 BoVW)
  features/handcrafted_features.py  LBP, HSV/RGB, HOG, Gabor
  features/bovw.py                dense DAISY + k-means codebook + spatial pyramid
  preprocessing.py                albumentations pipelines (classical branch)
  experiments/                    cnn_cv, svm_cv, fusion, robustness + earlier classical searches
notebooks/                        exploration notebooks and earlier search results
results/                          CV / held-out / robustness outputs of src/experiments
```

## Evaluated settings (config.py)

Used in the final model:

| setting | what it does | evaluated by |
|---|---|---|
| `SVM["bag_size"] = 5` | average 5 SVMs, each fit on 4/5 of the data | `src.experiments.svm_bagging` |
| `LIGHTING["mode"] = "auto"`, `["hard_only"] = True` | correct unusually dark/bright/flat images before prediction (hard set only) | `src.experiments.lighting` |
| `FUSION["unknown_score"] = "neg_entropy"`, `["unknown_keep_rate"] = 0.925` | score and threshold of the -1 rule | `src.experiments.unknown_loco`, `src.experiments.rejection` |

Implemented but off (no significant gain with the 224-px CNN):

| setting | what it does | evaluated by |
|---|---|---|
| `FUSION["rule"] = "stack"` | logistic-regression stacker instead of one CNN weight (helped the 128-px CNN only) | `src.experiments.fusion` |
| `CNN["swa"] = True` | stochastic weight averaging over the last 25% of epochs + BN recalibration | `cnn_cv --swa` |
| `CNN["tta_scales"] = (1.0, 0.8)` | also predict on a zoomed central crop (and its mirror) | `cnn_cv --tta-scales 1.0 0.8`, `tta_eval` |

## Reproducing the experiments

All model selection uses 5-fold stratified CV on a development split (80%, seed `33541943`).
The remaining 20% (126 images) is held out and only used to report results.

```bash
python -m src.experiments.cnn_cv --tag base                         # CNN CV + held-out
python -m src.experiments.svm_cv                                    # SVM feature variants
python -m src.experiments.fusion --cnn base --svm hand_hogpca256_bovw   # fusion rule, threshold
python -m src.experiments.robustness --cnn base --weight <w>        # corruption robustness

# SWA and multi-scale TTA: one run scores all 4 inference variants from the same networks
python -m src.experiments.cnn_cv --tag swa --swa --tta-scales 1.0 0.8
python -m src.experiments.fusion --cnn swa --variant swa_ms          # fuse a chosen variant
python -m src.experiments.svm_bagging --cnn res224                 # one SVM vs a bag of 5
python -m src.experiments.unknown_loco --image-size 128            # unknown (-1) detection
python -m src.experiments.lighting --cnn swa                        # test-time lighting normalization
python -m src.experiments.rejection --cnn swa --variant swa_flip    # keep rate vs rejected corrupted images
python -m src.experiments.tta_eval --tag res224                     # re-score saved fold models with multi-scale TTA
```

`src.experiments.fusion` writes `results/fusion_selected.json`; `python train.py --finalize`
copies it into `models/fusion.json`, so the last fusion run is the one that gets deployed.
