"""Dense-DAISY bag of visual words with a spatial pyramid (Lazebnik et al., CVPR 2006).

The codebook is learned with k-means on the training images only, so nothing pretrained
is used. Each image becomes a concatenation of L1-normalised visual-word histograms over
1x1, 2x2 and 4x4 grids, suitable for a chi-squared kernel SVM.
"""

import cv2
import numpy as np
from skimage.color import rgb2gray
from skimage.feature import daisy
from sklearn.cluster import MiniBatchKMeans


def dense_daisy(image, image_size=160, step=8, radius=15):
    """Return (descriptors (n, d), row/col positions in [0, 1)) for one RGB uint8 image."""
    small = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    gray = rgb2gray(small)
    desc = daisy(gray, step=step, radius=radius, rings=2, histograms=6, orientations=8)
    rows, cols, dim = desc.shape
    rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    positions = np.stack([(rr.ravel() + 0.5) / rows, (cc.ravel() + 0.5) / cols], axis=1)
    return desc.reshape(-1, dim).astype(np.float32), positions.astype(np.float32)


def extract_dense_descriptors(images, **options):
    """Dense DAISY descriptors for a batch of images (list of (desc, pos) tuples)."""
    return [dense_daisy(image, **options) for image in images]


class SpatialPyramidBoVW:
    """Learn a visual-word codebook and encode images as spatial-pyramid histograms."""

    def __init__(self, codebook_size=200, pyramid_levels=(1, 2, 4),
                 descriptors_per_image=300, seed=0):
        self.codebook_size = codebook_size
        self.pyramid_levels = tuple(pyramid_levels)
        self.descriptors_per_image = descriptors_per_image
        self.seed = seed

    def fit(self, descriptor_sets):
        rng = np.random.default_rng(self.seed)
        sample = []
        for desc, _ in descriptor_sets:
            take = min(self.descriptors_per_image, len(desc))
            sample.append(desc[rng.choice(len(desc), take, replace=False)])
        self.kmeans_ = MiniBatchKMeans(self.codebook_size, random_state=self.seed,
                                       batch_size=4096, n_init=3).fit(np.concatenate(sample))
        return self

    def transform(self, descriptor_sets):
        return np.stack([self._encode(desc, pos) for desc, pos in descriptor_sets])

    def _encode(self, desc, pos):
        words = self.kmeans_.predict(desc)
        k = self.codebook_size
        blocks = []
        for level in self.pyramid_levels:
            cell = np.minimum((pos * level).astype(int), level - 1)
            cell_id = cell[:, 0] * level + cell[:, 1]
            hist = np.bincount(cell_id * k + words, minlength=level * level * k)
            hist = hist.reshape(level * level, k).astype(np.float32)
            hist /= max(hist.sum(), 1.0)
            # Lazebnik weighting: finer levels count more (1/4, 1/4, 1/2 for 3 levels)
            blocks.append(hist.ravel() * self._level_weight(level))
        return np.concatenate(blocks)

    def _level_weight(self, level):
        levels = self.pyramid_levels
        index = levels.index(level)
        return 1.0 / 2 ** (len(levels) - 1) if index == 0 else 1.0 / 2 ** (len(levels) - index)
