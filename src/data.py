"""Loading and splitting of the campus image arrays."""

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

import config


def load_images(data_path=config.DATA_PATH, labels_path=None):
    """Load images (N, 224, 224, 3) uint8 and, if a path is given, integer labels."""
    images = np.load(data_path)
    images = images.reshape(-1, config.RAW_IMAGE_SIZE, config.RAW_IMAGE_SIZE, 3)
    if images.dtype != np.uint8:
        scale = 255.0 if images.max() <= 1.0 else 1.0
        images = np.clip(images * scale, 0, 255).astype(np.uint8)
    labels = None
    if labels_path is not None:
        labels = np.load(labels_path).astype(int).ravel()
    return images, labels


def holdout_split(images, labels, seed=config.SEED, test_size=config.HOLDOUT_SIZE):
    """Stratified development / held-out split (identical to the classical-CV notebooks)."""
    return train_test_split(images, labels, test_size=test_size,
                            stratify=labels, random_state=seed)


def cv_folds(labels, n_splits=config.CV_FOLDS, seed=config.SEED):
    """Return a list of (train_idx, val_idx) stratified folds."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(labels)), labels))
