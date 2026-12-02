"""Late fusion of the CNN ensemble and the SVM, confidence scores and unknown (-1) rejection.

Two fusion rules:
  linear  p = w * p_cnn + (1 - w) * p_svm                       (one weight, tuned on OOF)
  stack   p = softmax(A [log p_cnn, log p_svm] + b)              (multinomial logistic
          regression "stacker" fit on out-of-fold probabilities; Wolpert 1992)
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

import config

UNKNOWN = -1
EPS = 1e-6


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


class Stacker:
    """Multinomial logistic regression on the log-probabilities of both models.

    Unlike a single weight it can learn per-class trust (e.g. the SVM's colour/texture
    features for one class, the CNN for another). Strong L2 (small C) keeps 55 parameters
    from overfitting ~500 out-of-fold examples.
    """

    def __init__(self, C=0.1, coef=None, intercept=None):
        self.C = C
        self.coef = None if coef is None else np.asarray(coef)
        self.intercept = None if intercept is None else np.asarray(intercept)

    @staticmethod
    def features(cnn_proba, svm_proba):
        return np.hstack([np.log(cnn_proba + EPS), np.log(svm_proba + EPS)])

    def fit(self, cnn_proba, svm_proba, labels):
        lr = LogisticRegression(C=self.C, max_iter=5000).fit(
            self.features(cnn_proba, svm_proba), labels)
        self.coef, self.intercept = lr.coef_, lr.intercept_
        return self

    def predict_proba(self, cnn_proba, svm_proba):
        z = self.features(cnn_proba, svm_proba) @ self.coef.T + self.intercept
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def cross_val_proba(self, cnn_proba, svm_proba, labels, folds=5, seed=config.SEED):
        """Honest stacked probabilities: each row predicted by a stacker not fit on it."""
        out = np.zeros_like(cnn_proba)
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
        for tr, te in skf.split(cnn_proba, labels):
            out[te] = Stacker(self.C).fit(cnn_proba[tr], svm_proba[tr], labels[tr]).predict_proba(
                cnn_proba[te], svm_proba[te])
        return out

    def to_dict(self):
        return {"C": self.C, "coef": self.coef.tolist(), "intercept": self.intercept.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["C"], d["coef"], d["intercept"])


# --------------------------------------------------------------------------- unknown (-1)
def unknown_score(proba, kind="msp"):
    """Higher = more likely a known class.

    msp          maximum softmax probability (Hendrycks & Gimpel, ICLR 2017)
    neg_entropy  -H(p): uses the whole distribution, not only the top class
    margin       p_top1 - p_top2
    """
    if kind == "msp":
        return proba.max(1)
    if kind == "neg_entropy":
        return (proba * np.log(proba + EPS)).sum(1)
    if kind == "margin":
        top = np.sort(proba, axis=1)
        return top[:, -1] - top[:, -2]
    raise ValueError(f"unknown score kind {kind!r}")


def unknown_threshold(fused_oof, keep_rate=config.FUSION["unknown_keep_rate"], kind="msp"):
    """Score threshold that keeps `keep_rate` of known-class images."""
    return float(np.quantile(unknown_score(fused_oof, kind), 1.0 - keep_rate))


def predict_labels(proba, threshold=None, kind="msp"):
    """Return (labels, confidences); labels whose score is below `threshold` become UNKNOWN.

    The confidence reported is always the fused maximum class probability.
    """
    labels = proba.argmax(1)
    confidence = proba.max(1)
    if threshold is not None:
        labels = np.where(unknown_score(proba, kind) < threshold, UNKNOWN, labels)
    return labels, confidence


# --------------------------------------------------------------------------- deployed model
class SceneClassifier:
    """Loads the saved models from `model_dir` and produces fused predictions."""

    def __init__(self, model_dir=config.MODEL_DIR):
        import keras  # imported lazily so SVM-only use doesn't need TensorFlow start-up

        model_dir = Path(model_dir)
        self.meta = json.load(open(model_dir / "fusion.json"))
        self.rule = self.meta.get("fusion_rule", "linear")
        self.cnn_cfg = dict(config.CNN, **self.meta.get("cnn_config", {}))
        w = self.meta["cnn_weight"]
        need_cnn = self.rule == "stack" or w > 0
        need_svm = self.rule == "stack" or w < 1
        self.cnns = [keras.models.load_model(model_dir / name, compile=False)
                     for name in self.meta["cnn_files"]] if need_cnn else []
        svm_files = self.meta.get("svm_files", ["svm.joblib"])
        self.svms = [joblib.load(model_dir / name) for name in svm_files] if need_svm else []
        self.stacker = Stacker.from_dict(self.meta["stacker"]) if self.rule == "stack" else None
        self.lighting = dict(config.LIGHTING, **self.meta.get("lighting", {}))

    def svm_proba(self, images):
        """Average of the SVM bag; features are extracted once and shared by all members."""
        from src.models.svm import extract_features

        feats = extract_features(images, self.svms[0].cfg)
        return np.mean([svm.predict_proba_features(feats) for svm in self.svms], axis=0)

    def predict_proba(self, images, normalize=True):
        """Fused class probabilities; `normalize` applies the configured lighting mode."""
        from src.lighting import normalize_lighting
        from src.models.cnn import predict_cnn_proba

        if normalize:
            images = normalize_lighting(images, self.lighting["mode"], self.lighting)
        cnn = predict_cnn_proba(self.cnns, images, self.cnn_cfg) if self.cnns else 0.0
        svm = self.svm_proba(images) if self.svms else 0.0
        if self.stacker is not None:
            return self.stacker.predict_proba(cnn, svm)
        return fuse(cnn, svm, self.meta["cnn_weight"])

    def predict(self, images, allow_unknown=False):
        threshold = self.meta["unknown_threshold"] if allow_unknown else None
        normalize = allow_unknown or not self.lighting.get("hard_only", True)
        return predict_labels(self.predict_proba(images, normalize), threshold,
                              self.meta.get("unknown_score", "msp"))
