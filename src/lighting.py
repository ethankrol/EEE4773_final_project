"""Test-time lighting normalization: move an image's brightness and contrast toward the
training-set range before it reaches the CNN and SVM. No retraining is needed.

Modes:
  none     leave images unchanged
  gamma    gamma-correct every image so its mean luminance equals the training median
  stretch  scale every image's contrast around its mean to the training median std
  both     stretch, then gamma
  auto     only correct images outside the training range: gamma toward the nearest bound of
           the 5-95% mean-luminance range, and stretch contrast up to the 5th-percentile std.
           Typical photos pass through unchanged.
"""

import numpy as np

import config


def luminance(x):
    """Rec. 601 luma of float RGB in [0, 1]."""
    return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114


def lighting_stats(images):
    """Training-set statistics that config.LIGHTING stores (computed once, offline)."""
    y = luminance(images.astype(np.float32) / 255.0)
    means, stds = y.mean(axis=(1, 2)), y.std(axis=(1, 2))
    return {"mean_median": float(np.median(means)),
            "mean_range": [float(v) for v in np.percentile(means, (5, 95))],
            "std_median": float(np.median(stds)),
            "std_range": [float(v) for v in np.percentile(stds, (5, 95))]}


def _normalize_one(image, mode, stats):
    x = image.astype(np.float32) / 255.0
    y = luminance(x)
    std = float(y.std())
    if mode in ("stretch", "both"):
        target_std = stats["std_median"]
    elif mode == "auto" and std < stats["std_range"][0]:
        target_std = stats["std_range"][0]
    else:
        target_std = None
    if target_std is not None and std > 1e-3:
        gain = float(np.clip(target_std / std, 0.5, 4.0))
        mean = float(y.mean())
        x = np.clip((x - mean) * gain + mean, 0.0, 1.0)
        y = luminance(x)

    mean = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
    if mode in ("gamma", "both"):
        target = stats["mean_median"]
    elif mode == "auto":
        target = float(np.clip(mean, *stats["mean_range"]))
    else:
        target = mean
    # mean(x ** g) != mean(x) ** g, so a few fixed-point steps are needed to reach the target
    for _ in range(4):
        if abs(target - mean) < 0.005:
            break
        gamma = float(np.clip(np.log(target) / np.log(mean), 0.3, 3.0))
        x = x ** gamma
        mean = float(np.clip(luminance(x).mean(), 1e-3, 1 - 1e-3))
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def normalize_lighting(images, mode="none", stats=None):
    """Apply a lighting mode to a batch of uint8 RGB images (N, H, W, 3)."""
    if mode == "none":
        return images
    stats = stats or config.LIGHTING
    return np.stack([_normalize_one(image, mode, stats) for image in images])
