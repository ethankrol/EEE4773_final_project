"""From-scratch residual CNN for campus scene classification (Keras 3 / TensorFlow)."""

import math

import albumentations as A
import cv2
import keras
import numpy as np
from keras import layers

import config

BN_MOMENTUM = 0.9  # default 0.99 adapts too slowly with ~16 steps per epoch


# --------------------------------------------------------------------------- model
def _residual_block(x, filters, stride, weight_decay):
    """Basic residual block: conv-BN-ReLU-conv-BN + shortcut."""
    reg = keras.regularizers.l2(weight_decay) if weight_decay else None
    shortcut = x
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False,
                      kernel_regularizer=reg)(x)
    y = layers.BatchNormalization(momentum=BN_MOMENTUM)(y)
    y = layers.ReLU()(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_regularizer=reg)(y)
    y = layers.BatchNormalization(momentum=BN_MOMENTUM)(y)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False,
                                 kernel_regularizer=reg)(shortcut)
        shortcut = layers.BatchNormalization(momentum=BN_MOMENTUM)(shortcut)
    return layers.ReLU()(layers.Add()([y, shortcut]))


def build_cnn(cfg=config.CNN, num_classes=config.NUM_CLASSES):
    """Small ResNet: stem -> residual stages -> global average pooling -> softmax.

    Input is uint8-range RGB (0-255); normalisation is inside the model so raw pixels
    can never reach the convolutions un-scaled.
    """
    size = cfg["image_size"]
    inputs = keras.Input((size, size, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = layers.Conv2D(cfg["widths"][0], 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
    x = layers.ReLU()(x)
    for stage, filters in enumerate(cfg["widths"]):
        for block in range(cfg["blocks_per_stage"]):
            stride = 2 if (block == 0 and stage > 0) else 1
            x = _residual_block(x, filters, stride, weight_decay=0.0)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(cfg["dropout"])(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="campus_resnet")


# --------------------------------------------------------------------------- data
def make_train_augmentation(size, extra=False, crop_min_scale=0.35):
    """Geometric, photometric and corruption augmentations (robustness for the hard set).

    extra=True adds weather effects and strong lighting changes, applied to every class
    (outdoor-only weather would teach the model that "weather means outdoor").
    """
    extra_ops = [
        A.OneOf([
            A.RandomFog(fog_coef_range=(0.1, 0.35), alpha_coef=0.08),
            A.RandomRain(rain_type="drizzle", drop_length=10, blur_value=3,
                         brightness_coefficient=0.85),
            A.RandomSnow(snow_point_range=(0.1, 0.25), brightness_coeff=1.5),
            A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2),
                           shadow_intensity_range=(0.3, 0.6)),
            A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), src_radius=30,
                             num_flare_circles_range=(1, 3)),
        ], p=0.25),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=(-0.5, 0.4), contrast_limit=(-0.5, 0.3)),
            A.RandomGamma(gamma_limit=(50, 250)),       # >100 darkens, <100 brightens
        ], p=0.3),
    ] if extra else []
    return A.Compose([
        A.RandomResizedCrop(size=(size, size), scale=(crop_min_scale, 1.0), ratio=(0.75, 1.33)),
        A.HorizontalFlip(p=0.5),
        A.Affine(rotate=(-12, 12), shear=(-6, 6), border_mode=cv2.BORDER_REFLECT_101, p=0.3),
        A.OneOf([
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.04),
            A.RandomGamma(gamma_limit=(65, 140)),
            A.CLAHE(),
        ], p=0.7),
        *extra_ops,
        A.ToGray(p=0.1),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5)),
            A.MotionBlur(blur_limit=5),
            A.GaussNoise(std_range=(0.02, 0.08)),
            A.ImageCompression(quality_range=(30, 80)),
        ], p=0.3),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.08, 0.25),
                        hole_width_range=(0.08, 0.25), p=0.3),
    ])


def resize_batch(images, size):
    """Deterministic area-resize of uint8 images to the network resolution (float32)."""
    return np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
                     for im in images]).astype(np.float32)


class AugmentedSequence(keras.utils.PyDataset):
    """Yields freshly augmented, MixUp/CutMix-mixed batches each epoch."""

    def __init__(self, images, labels, cfg, seed=0, **kwargs):
        super().__init__(workers=cfg.get("workers", 1), use_multiprocessing=False, **kwargs)
        self.images, self.labels, self.cfg = images, labels, cfg
        self.batch_size = cfg["batch_size"]
        self.aug = make_train_augmentation(cfg["image_size"], extra=cfg.get("extra_aug", False),
                                           crop_min_scale=cfg.get("crop_min_scale", 0.35))
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(images))

    def __len__(self):
        return math.ceil(len(self.images) / self.batch_size)

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.images))

    def __getitem__(self, idx):
        rng = np.random.default_rng((int(self.rng.integers(1 << 31)), idx))
        ids = self.order[idx * self.batch_size:(idx + 1) * self.batch_size]
        x = np.stack([self.aug(image=self.images[i])["image"] for i in ids]).astype(np.float32)
        y = keras.utils.to_categorical(self.labels[ids], config.NUM_CLASSES).astype(np.float32)
        if len(ids) > 1 and rng.random() < self.cfg["mix_prob"]:
            x, y = (_cutmix if rng.random() < self.cfg.get("cutmix_share", 0.5) else _mixup)(x, y, self.cfg, rng)
        return x, y


def _mixup(x, y, cfg, rng):
    lam = rng.beta(cfg["mixup_alpha"], cfg["mixup_alpha"])
    perm = rng.permutation(len(x))
    return lam * x + (1 - lam) * x[perm], lam * y + (1 - lam) * y[perm]


def _cutmix(x, y, cfg, rng):
    lam = rng.beta(cfg["cutmix_alpha"], cfg["cutmix_alpha"])
    perm = rng.permutation(len(x))
    h, w = x.shape[1:3]
    ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
    cy, cx = rng.integers(h), rng.integers(w)
    y0, y1 = np.clip([cy - ch // 2, cy + ch // 2], 0, h)
    x0, x1 = np.clip([cx - cw // 2, cx + cw // 2], 0, w)
    x = x.copy()
    x[:, y0:y1, x0:x1] = x[perm, y0:y1, x0:x1]
    lam = 1 - ((y1 - y0) * (x1 - x0) / (h * w))
    return x, lam * y + (1 - lam) * y[perm]


# --------------------------------------------------------------------------- weight averaging
class WeightAverager(keras.callbacks.Callback):
    """Stochastic Weight Averaging (Izmailov et al., UAI 2018) over the last epochs.

    Keeps a running mean of the weights at the end of every epoch from `start_epoch` on.
    With ~13 noisy steps per epoch and MixUp/CutMix, the last-epoch weights jump around
    (train accuracy swings 0.82-0.94 between consecutive epochs); their average sits in a
    flatter region of the loss, which usually generalises better on small datasets.
    """

    def __init__(self, start_epoch):
        super().__init__()
        self.start_epoch = start_epoch
        self.average, self.count = None, 0

    def on_epoch_end(self, epoch, logs=None):
        if epoch + 1 < self.start_epoch:
            return
        weights = self.model.get_weights()
        self.count += 1
        if self.average is None:
            self.average = [w.astype(np.float64) for w in weights]
        else:
            for a, w in zip(self.average, weights):
                a += (w - a) / self.count

    def apply(self, model, images, cfg):
        """Load the averaged weights, then re-estimate BatchNorm statistics for them."""
        model.set_weights([a.astype(w.dtype) for a, w in zip(self.average, model.get_weights())])
        recalibrate_batchnorm(model, images, cfg)


def recalibrate_batchnorm(model, images, cfg, passes=3, batch_size=32, seed=0):
    """Recompute BN running mean/variance with forward passes over clean training images.

    Averaged weights do not match the running statistics accumulated during training, so
    SWA needs this step. Clean (un-augmented) images also match the test-time input.
    """
    x = resize_batch(images, cfg["image_size"])
    rng = np.random.default_rng(seed)
    for _ in range(passes):
        order = rng.permutation(len(x))
        for i in range(0, len(x) - batch_size + 1, batch_size):
            model(x[order[i:i + batch_size]], training=True)  # updates BN moving stats only


# --------------------------------------------------------------------------- train / predict
def train_cnn(images, labels, cfg=config.CNN, seed=0, val_images=None, val_labels=None,
              verbose=2):
    """Train one CNN from scratch; returns (model, history).

    If cfg["swa"] is set, the returned model carries the SWA-averaged weights.
    """
    model, history, averager = fit_cnn(images, labels, cfg, seed, val_images, val_labels, verbose)
    if averager is not None:
        averager.apply(model, images, cfg)
    return model, history


def fit_cnn(images, labels, cfg=config.CNN, seed=0, val_images=None, val_labels=None,
            verbose=2):
    """Train one CNN from scratch with a fixed cosine schedule.

    Returns (model with final-epoch weights, history, WeightAverager or None). The final
    weights are kept (no checkpoint selection), so validation data is only monitored, never
    used to choose the model.
    """
    _enable_gpu_memory_growth()
    keras.utils.set_random_seed(seed)
    model = build_cnn(cfg)
    data = AugmentedSequence(images, labels, cfg, seed=seed)
    steps = cfg["epochs"] * len(data)
    warmup = min(cfg["warmup_epochs"], cfg["epochs"] // 5) * len(data)  # short runs: less warmup
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=cfg["learning_rate"] / 10, decay_steps=steps - warmup,
        warmup_target=cfg["learning_rate"], warmup_steps=warmup, alpha=0.01)
    model.compile(
        optimizer=keras.optimizers.AdamW(schedule, weight_decay=cfg["weight_decay"]),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=cfg["label_smoothing"]),
        metrics=["accuracy"],
        jit_compile=False)  # XLA on GPU intermittently fails with CUDNN_STATUS_EXECUTION_FAILED
    validation = None
    if val_images is not None:
        validation = (resize_batch(val_images, cfg["image_size"]),
                      keras.utils.to_categorical(val_labels, config.NUM_CLASSES))
    averager = None
    if cfg.get("swa"):
        averager = WeightAverager(start_epoch=int(cfg["epochs"] * cfg.get("swa_start", 0.75)))
    history = model.fit(data, epochs=cfg["epochs"], validation_data=validation,
                        validation_freq=10, verbose=verbose,
                        callbacks=[averager] if averager else None)
    return model, history.history, averager


def _enable_gpu_memory_growth():
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:  # already initialised
            pass


def center_crop(images, fraction):
    """Central square crop keeping `fraction` of the side length."""
    if fraction >= 1.0:
        return images
    side = images.shape[1]
    crop = int(round(side * fraction))
    start = (side - crop) // 2
    return images[:, start:start + crop, start:start + crop]


def tta_views(images, cfg):
    """Test-time views: each scale in cfg["tta_scales"] (central crop, then resized, cut from
    the full 224-px image so zoomed views keep detail), plus their mirror images if cfg["tta"].
    Training uses RandomResizedCrop(scale 0.35-1), so zoomed-in views are in-distribution.
    """
    views = []
    for fraction in cfg.get("tta_scales", (1.0,)):
        x = resize_batch(center_crop(images, fraction), cfg["image_size"])
        views.append(x)
        if cfg.get("tta", True):
            views.append(x[:, :, ::-1])
    return views


def predict_cnn_proba(models, images, cfg=config.CNN):
    """Average softmax over a list of models and the test-time views."""
    if not isinstance(models, (list, tuple)):
        models = [models]
    views = tta_views(images, cfg)
    probs = [m.predict(v, batch_size=64, verbose=0) for m in models for v in views]
    return np.mean(probs, axis=0)


def penultimate_model(model):
    """Model mapping the input to the global-average-pooled features (for OOD scoring)."""
    pool = next(layer for layer in model.layers
                if isinstance(layer, keras.layers.GlobalAveragePooling2D))
    return keras.Model(model.inputs, pool.output)
