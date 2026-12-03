"""Report figure: one training image per class with example augmentations.  python -m src.experiments.plot_augmentations"""
import numpy as np, albumentations as A, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config
from src.data import load_images
from src.models.cnn import make_train_augmentation
x, y = load_images(config.DATA_PATH, config.LABELS_PATH)
S = 224; rng = np.random.default_rng(3)
idx = [np.flatnonzero(y == c)[5] for c in range(5)]
R = cv2.BORDER_REFLECT_101
cols = {
 "Original": None,
 "Random crop\n+ flip": A.Compose([A.RandomResizedCrop((S,S), scale=(0.35,0.6), p=1), A.HorizontalFlip(p=1)]),
 "Rotate / shear": A.Affine(rotate=(12,12), shear=(6,6), border_mode=R, p=1),
 "Color jitter": A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.04, p=1),
 "Blur / noise": A.Compose([A.GaussianBlur(blur_limit=(5,5), p=1), A.GaussNoise(std_range=(0.06,0.06), p=1)]),
 "Cutout": A.CoarseDropout(num_holes_range=(3,3), hole_height_range=(0.15,0.25), hole_width_range=(0.15,0.25), p=1),
 "Fog*": A.RandomFog(fog_coef_range=(0.3,0.35), alpha_coef=0.08, p=1),
 "Dark lighting*": A.RandomGamma(gamma_limit=(230,230), p=1),
 "Full pipeline": make_train_augmentation(S, extra=True),
 "MixUp": "mixup", "CutMix": "cutmix",
}
names = ["Classroom", "Library", "Cafeteria", "Parking", "Outdoor"]
fig, ax = plt.subplots(5, len(cols), figsize=(1.75*len(cols), 1.85*5))
for r, i in enumerate(idx):
    img = cv2.resize(x[i], (S, S), interpolation=cv2.INTER_AREA)
    other = cv2.resize(x[idx[(r+2) % 5]], (S, S), interpolation=cv2.INTER_AREA)
    for c, (title, t) in enumerate(cols.items()):
        if t is None: out = img
        elif t == "mixup": out = (0.6*img + 0.4*other).astype(np.uint8)
        elif t == "cutmix":
            out = img.copy(); h = w = int(S*0.5); y0, x0 = 30, 90; out[y0:y0+h, x0:x0+w] = other[y0:y0+h, x0:x0+w]
        else: out = A.Compose([t], seed=r*10+c)(image=img)["image"]
        a = ax[r, c]; a.imshow(out); a.set_xticks([]); a.set_yticks([])
        if r == 0: a.set_title(title, fontsize=9)
        if c == 0: a.set_ylabel(names[r], fontsize=10)
fig.text(0.5, 0.005, "* weather / strong-lighting augmentation (--extra-aug).  MixUp/CutMix mix the shown image with another class; labels are mixed in the same proportion.", ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig("results/figures/augmentations.png", dpi=200)
print("saved")

# ---- compact version: one image, one example per augmentation category (single-column figure)
img = cv2.resize(x[idx[3]], (S, S), interpolation=cv2.INTER_AREA)          # Parking example
other = cv2.resize(x[idx[0]], (S, S), interpolation=cv2.INTER_AREA)        # Classroom, for mixing
cut = img.copy(); cut[30:142, 90:202] = other[30:142, 90:202]
panels = [
    ("Original", img),
    ("Geometric\n(crop, flip, rotate)", A.Compose([A.RandomResizedCrop((S, S), scale=(0.5, 0.6), p=1),
                                                    A.HorizontalFlip(p=1),
                                                    A.Affine(rotate=(10, 10), border_mode=R, p=1)], seed=1)(image=img)["image"]),
    ("Color\n(jitter)", A.Compose([A.ColorJitter(0.3, 0.3, 0.3, 0.04, p=1)], seed=2)(image=img)["image"]),
    ("Degradation\n(blur, noise)", A.Compose([A.GaussianBlur(blur_limit=(5, 5), p=1),
                                              A.GaussNoise(std_range=(0.06, 0.06), p=1)], seed=3)(image=img)["image"]),
    ("Occlusion\n(cutout)", A.Compose([A.CoarseDropout(num_holes_range=(3, 3), hole_height_range=(0.15, 0.25),
                                                       hole_width_range=(0.15, 0.25), p=1)], seed=4)(image=img)["image"]),
    ("Weather\n(fog)", A.Compose([A.RandomFog(fog_coef_range=(0.3, 0.35), alpha_coef=0.08, p=1)], seed=5)(image=img)["image"]),
    ("Lighting\n(strong darkening)", A.Compose([A.RandomGamma(gamma_limit=(230, 230), p=1)], seed=6)(image=img)["image"]),
    ("Mixing\n(CutMix)", cut),
]
fig, ax = plt.subplots(2, 4, figsize=(7.0, 4.4))
for a, (title, im) in zip(ax.ravel(), panels):
    a.imshow(im); a.set_title(title, fontsize=8); a.axis("off")
fig.tight_layout(pad=0.3, h_pad=1.2, w_pad=0.4)
fig.savefig("results/figures/augmentations_compact.png", dpi=300)
print("saved compact")
