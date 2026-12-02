"""Handcrafted-feature SVM: RBF kernel on LBP/HSV/HOG + chi-squared kernel on spatial BoVW.

Builds on the classical-CV pipeline (group-balanced LBP+HSV+HOG RBF SVM, 0.796 CV macro-F1)
and adds a dense-DAISY spatial-pyramid bag-of-visual-words channel. The two kernels are
summed (a simple multiple-kernel SVM) and probabilities come from Platt scaling.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import (additive_chi2_kernel, chi2_kernel,
                                      euclidean_distances)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
from src.features.bovw import SpatialPyramidBoVW, extract_dense_descriptors
from src.features.handcrafted_features import extract_feature_dataset
from src.preprocessing import augment_training_images


def extract_features(images, cfg=config.SVM):
    """Raw per-image features (deterministic, so they can be cached across CV folds)."""
    feats = {"hand": extract_feature_dataset(images, cfg["feature_groups"],
                                             **cfg["feature_options"])}
    if cfg["use_bovw"]:
        b = cfg["bovw"]
        feats["daisy"] = extract_dense_descriptors(
            images, image_size=b["image_size"], step=b["step"], radius=b["radius"])
    return feats


def subset_features(feats, idx):
    """Index a feature dict returned by extract_features."""
    out = {"hand": {g: v[idx] for g, v in feats["hand"].items()}}
    if "daisy" in feats:
        out["daisy"] = [feats["daisy"][i] for i in idx]
    return out


def concat_features(*feature_dicts):
    """Concatenate several feature dicts along the sample axis."""
    out = {"hand": {g: np.concatenate([f["hand"][g] for f in feature_dicts])
                    for g in feature_dicts[0]["hand"]}}
    if "daisy" in feature_dicts[0]:
        out["daisy"] = [d for f in feature_dicts for d in f["daisy"]]
    return out


class SceneSvm:
    """Multiple-kernel SVM over handcrafted and bag-of-visual-words features."""

    def __init__(self, cfg=config.SVM, seed=config.SEED):
        self.cfg = cfg
        self.seed = seed

    # ----------------------------------------------------------------- feature level
    def _hand_matrix(self, hand, fit=False):
        blocks = []
        if fit:
            self.scalers_, self.pcas_, self.group_norms_ = {}, {}, {}
        for group in self.cfg["feature_groups"]:
            values = hand[group]
            if fit:
                self.scalers_[group] = StandardScaler().fit(values)
            values = self.scalers_[group].transform(values)
            pca_dims = self.cfg.get("hog_pca")
            if group == "hog" and pca_dims:
                if fit:
                    self.pcas_[group] = PCA(pca_dims, random_state=self.seed).fit(values)
                values = self.pcas_[group].transform(values)
            # Balance group influence: every block gets unit total variance. (Equals the
            # original 1/sqrt(dims) for standardised blocks, but stays correct after PCA.)
            if fit:
                self.group_norms_[group] = float(np.sqrt(values.var(axis=0).sum()))
            blocks.append(values / self.group_norms_[group])
        if not blocks:
            return np.zeros((len(next(iter(hand.values()), [])) if hand else 0, 0), np.float32)
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def _kernel(self, hand, bovw):
        kernel = 0.0
        if self.hand_train_.shape[1]:
            d2 = euclidean_distances(hand, self.hand_train_, squared=True)
            kernel = np.exp(-self.gamma_ * d2)
        if bovw is not None:
            kernel += self.cfg.get("bovw_weight", 1.0) * chi2_kernel(
                bovw, self.bovw_train_, gamma=self.chi2_gamma_)
        return kernel

    def fit_features(self, feats, labels):
        self.hand_train_ = self._hand_matrix(feats["hand"], fit=True)
        dims = self.hand_train_.shape[1]
        variance = float(self.hand_train_.var()) if dims else 1.0
        self.gamma_ = self.cfg["gamma_multiplier"] / (max(dims, 1) * variance)
        self.bovw_train_ = None
        if "daisy" in feats:
            b = self.cfg["bovw"]
            self.bovw_ = SpatialPyramidBoVW(b["codebook_size"], b["pyramid_levels"],
                                            b["descriptors_per_image"], self.seed)
            self.bovw_train_ = self.bovw_.fit(feats["daisy"]).transform(feats["daisy"])
            # gamma = 1 / mean chi2 distance between training histograms
            sample = self.bovw_train_[:: max(1, len(self.bovw_train_) // 300)]
            self.chi2_gamma_ = 1.0 / float(-additive_chi2_kernel(sample).mean())
        self.classifier_ = SVC(C=self.cfg["C"], kernel="precomputed", probability=True,
                               class_weight="balanced", random_state=self.seed)
        self.classifier_.fit(self._kernel(self.hand_train_, self.bovw_train_), labels)
        return self

    def predict_proba_features(self, feats):
        hand = self._hand_matrix(feats["hand"])
        bovw = self.bovw_.transform(feats["daisy"]) if "daisy" in feats else None
        return self.classifier_.predict_proba(self._kernel(hand, bovw))

    # ----------------------------------------------------------------- image level
    def fit(self, images, labels):
        images, labels = augment_training_images(
            images, labels, copies_per_image=self.cfg["augmentation_copies"], seed=self.seed)
        return self.fit_features(extract_features(images, self.cfg), labels)

    def predict_proba(self, images):
        return self.predict_proba_features(extract_features(images, self.cfg))

    def compact(self):
        """Drop training rows that are not support vectors (smaller saved model)."""
        sv = self.classifier_.support_
        # Only support-vector columns of the kernel matter at prediction time.
        self.hand_train_ = self.hand_train_[sv]
        if self.bovw_train_ is not None:
            self.bovw_train_ = self.bovw_train_[sv]
        self.classifier_ = _SupportVectorView(self.classifier_)
        # float32 storage halves the file size (~40 MB) without changing predictions
        self.hand_train_ = self.hand_train_.astype(np.float32)
        if self.bovw_train_ is not None:
            self.bovw_train_ = self.bovw_train_.astype(np.float32)
        for pca in self.pcas_.values():
            pca.components_ = pca.components_.astype(np.float32)
        return self


class _SupportVectorView:
    """Wraps a fitted precomputed-kernel SVC so it accepts kernels against support vectors only."""

    def __init__(self, svc):
        self.svc = svc
        self.n_train = svc.shape_fit_[0]
        self.support = svc.support_

    def predict_proba(self, kernel_sv):
        full = np.zeros((kernel_sv.shape[0], self.n_train), dtype=np.float64)
        full[:, self.support] = kernel_sv
        return self.svc.predict_proba(full)


def fit_svm_bag(images, labels, cfg=config.SVM, bag_size=5, seed=config.SEED):
    """Fit `bag_size` SVMs, member i on all images except stratified fold i (plus their
    augmented copies). Their averaged probabilities match the out-of-fold SVM probabilities
    the fusion rule is tuned on (scale and calibration) better than one SVM fit on everything.
    Features are extracted once and shared by all members.
    """
    from sklearn.model_selection import StratifiedKFold

    copies = cfg["augmentation_copies"]
    all_x, all_y = augment_training_images(images, labels, copies_per_image=copies, seed=seed)
    feats = extract_features(all_x, cfg)
    n = len(images)
    source = np.concatenate([np.arange(n), np.repeat(np.arange(n), copies)])  # original index
    members = []
    folds = StratifiedKFold(bag_size, shuffle=True, random_state=seed).split(np.zeros(n), labels)
    for i, (train_idx, _) in enumerate(folds):
        rows = np.flatnonzero(np.isin(source, train_idx))
        svm = SceneSvm(cfg, seed=seed).fit_features(subset_features(feats, rows), all_y[rows])
        members.append(svm.compact())
        print(f"SVM bag member {i + 1}/{bag_size} fit on {len(rows)} images", flush=True)
    return members
