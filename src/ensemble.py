"""Late fusion of the CNN ensemble and the SVM, confidence scores and unknown (-1) rejection."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score, log_loss

import config

UNKNOWN = -1


def fuse(cnn_proba, svm_proba, cnn_weight):
    """Weighted average of the two models' class probabilities."""
    return cnn_weight * cnn_proba + (1.0 - cnn_weight) * svm_proba


def tune_fusion_weight(cnn_oof, svm_oof, labels, grid=np.linspace(0, 1, 21)):
    """Pick the CNN weight maximising out-of-fold weighted F1 (log-loss breaks ties)."""
    scored = []
    for w in grid:
        p = fuse(cnn_oof, svm_oof, w)
        scored.append((f1_score(labels, p.argmax(1), average="weighted"),
                       -log_loss(labels, p / p.sum(1, keepdims=True), labels=range(config.NUM_CLASSES)),
                       float(w)))
    best = max(scored)
    return best[2], [(w, f1) for f1, _, w in scored]


def unknown_threshold(fused_oof, keep_rate=config.FUSION["unknown_keep_rate"]):
    """Confidence threshold that keeps `keep_rate` of known-class images."""
    return float(np.quantile(fused_oof.max(1), 1.0 - keep_rate))


def predict_labels(proba, threshold=None):
    """Return (labels, confidences); labels below `threshold` become UNKNOWN."""
    labels = proba.argmax(1)
    confidence = proba.max(1)
    if threshold is not None:
        labels = np.where(confidence < threshold, UNKNOWN, labels)
    return labels, confidence


class SceneClassifier:
    """Loads the saved models from `model_dir` and produces fused predictions."""

    def __init__(self, model_dir=config.MODEL_DIR):
        import keras  # imported lazily so SVM-only use doesn't need TensorFlow start-up

        model_dir = Path(model_dir)
        self.meta = json.load(open(model_dir / "fusion.json"))
        self.cnn_cfg = dict(config.CNN, **self.meta.get("cnn_config", {}))
        self.cnns = [keras.models.load_model(model_dir / name, compile=False)
                     for name in self.meta["cnn_files"]]
        self.svm = joblib.load(model_dir / "svm.joblib") if self.meta["cnn_weight"] < 1 else None

    def predict_proba(self, images):
        from src.models.cnn import predict_cnn_proba

        w = self.meta["cnn_weight"]
        cnn = predict_cnn_proba(self.cnns, images, self.cnn_cfg) if w > 0 else 0.0
        svm = self.svm.predict_proba(images) if self.svm is not None else 0.0
        return fuse(cnn, svm, w)

    def predict(self, images, allow_unknown=False):
        threshold = self.meta["unknown_threshold"] if allow_unknown else None
        return predict_labels(self.predict_proba(images), threshold)
