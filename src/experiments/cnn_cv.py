"""5-fold CV of the from-scratch CNN on the development set + held-out evaluation.

    python -m src.experiments.cnn_cv --tag base                 # all folds sequentially
    python -m src.experiments.cnn_cv --tag base --fold 2        # one fold (SLURM array job)
    python -m src.experiments.cnn_cv --tag base --merge         # combine finished folds

Ablation flags (each run needs its own --tag):
    --epochs N  --image-size N  --mix-prob P  --label-smoothing S  --no-aug  --no-tta  --extra-aug
    --swa [--swa-start F]      also evaluate stochastic weight averaging (+ BN recalibration)
    --tta-scales 1.0 0.8       also evaluate multi-scale (zoomed central crop) test-time views

One run scores every inference variant from the same trained networks:
    final_flip  final-epoch weights, flip TTA          (= the baseline recipe)
    final_ms    final-epoch weights, multi-scale + flip TTA
    swa_flip    SWA weights, flip TTA
    swa_ms      SWA weights, multi-scale + flip TTA
Saves out-of-fold probabilities (for fusion tuning) and fold-ensemble held-out probabilities,
per variant (probabilities_<variant>.npz); probabilities.npz holds the variant the flags select.
"""

import argparse
import json
import time

import numpy as np

import config
from src.data import cv_folds, holdout_split, load_images
from src.metrics import fmt, summarize


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="base")
    parser.add_argument("--epochs", type=int, default=config.CNN["epochs"])
    parser.add_argument("--image-size", type=int, default=config.CNN["image_size"])
    parser.add_argument("--mix-prob", type=float, default=config.CNN["mix_prob"])
    parser.add_argument("--label-smoothing", type=float, default=config.CNN["label_smoothing"])
    parser.add_argument("--no-aug", action="store_true", help="resize only, no augmentation")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--extra-aug", action="store_true",
                        help="add weather + strong lighting augmentation (all classes)")
    parser.add_argument("--crop-min", type=float, default=config.CNN["crop_min_scale"],
                        help="smallest random-crop area (keeps the deciding object in view)")
    parser.add_argument("--cutmix-share", type=float, default=config.CNN["cutmix_share"],
                        help="fraction of mixed batches using CutMix instead of MixUp")
    parser.add_argument("--swa", action="store_true", help="also evaluate SWA weights")
    parser.add_argument("--swa-start", type=float, default=config.CNN["swa_start"],
                        help="fraction of training after which weights are averaged")
    parser.add_argument("--tta-scales", type=float, nargs="+", default=None,
                        help="also evaluate these central-crop fractions at test time")
    parser.add_argument("--fold", type=int, help="run only this fold (0-based)")
    parser.add_argument("--merge", action="store_true", help="merge saved per-fold results")
    return parser.parse_args()


def variant_cfgs(cfg, swa, scales):
    """Inference variants -> (uses SWA weights, config for predict_cnn_proba)."""
    flip = dict(cfg, tta_scales=(1.0,))
    out = {"final_flip": (False, flip)}
    if scales:
        out["final_ms"] = (False, dict(cfg, tta_scales=tuple(scales)))
    if swa:
        out["swa_flip"] = (True, flip)
        if scales:
            out["swa_ms"] = (True, dict(cfg, tta_scales=tuple(scales)))
    return out


def primary_variant(swa, scales):
    return ("swa" if swa else "final") + ("_ms" if scales else "_flip")


def run_fold(k, cfg, out, dev_x, dev_y, hold_x, no_aug=False, swa=False, scales=None):
    import src.models.cnn as cnn

    if no_aug:
        import albumentations as A
        cnn.make_train_augmentation = lambda size, **_: A.Compose([A.Resize(size, size)])
    tr, va = cv_folds(dev_y)[k]
    start = time.time()
    model, history, averager = cnn.fit_cnn(dev_x[tr], dev_y[tr], dict(cfg, swa=swa), seed=k,
                                           val_images=dev_x[va], val_labels=dev_y[va], verbose=2)
    variants = variant_cfgs(cfg, swa, scales)
    probs = {}
    for use_swa in (False, True):
        if use_swa:
            if averager is None:
                break
            averager.apply(model, dev_x[tr], cfg)
        for name, (v_swa, v_cfg) in variants.items():
            if v_swa == use_swa:
                probs[f"oof_{name}"] = cnn.predict_cnn_proba(model, dev_x[va], v_cfg)
                probs[f"holdout_{name}"] = cnn.predict_cnn_proba(model, hold_x, v_cfg)
                print(f"[fold {k + 1}] {name:10s} {fmt(summarize(dev_y[va], probs[f'oof_{name}'].argmax(1)))}",
                      flush=True)
    primary = primary_variant(swa, scales)
    print(f"[fold {k + 1}] done ({time.time() - start:.0f}s)", flush=True)
    model.save(out / f"cnn_fold{k}.keras")  # SWA weights if --swa
    np.savez(out / f"fold{k}.npz", val_idx=va, oof=probs[f"oof_{primary}"],
             holdout=probs[f"holdout_{primary}"], **probs)
    json.dump({key: [float(v) for v in vals] for key, vals in history.items()},
              open(out / f"history_fold{k}.json", "w"))


def merge(cfg, out, dev_y, hold_y):
    files = [out / f"fold{k}.npz" for k in range(config.CV_FOLDS)]
    files = [f for f in files if f.exists()]
    if not files:
        raise SystemExit(f"no finished folds in {out}")
    if len(files) < config.CV_FOLDS:
        print(f"only {len(files)} of {config.CV_FOLDS} folds finished")
    first = np.load(files[0])
    names = [""] + sorted(key[4:] for key in first.files if key.startswith("oof_"))
    summary = {}
    for name in names:
        oof_key, hold_key = ("oof", "holdout") if not name else (f"oof_{name}", f"holdout_{name}")
        oof = np.zeros((len(dev_y), config.NUM_CLASSES), dtype=np.float32)
        hold_probs, done, fold_metrics = [], [], []
        for path in files:
            f = np.load(path)
            oof[f["val_idx"]] = f[oof_key]
            hold_probs.append(f[hold_key])
            done.append(f["val_idx"])
            fold_metrics.append(summarize(dev_y[f["val_idx"]], f[oof_key].argmax(1)))
        done = np.concatenate(done)
        oof_metrics = summarize(dev_y[done], oof[done].argmax(1))
        hold_proba = np.mean(hold_probs, axis=0)
        hold_metrics = summarize(hold_y, hold_proba.argmax(1))
        label = name or "selected"
        print(f"{label:10s} CV (out-of-fold): {fmt(oof_metrics)} | held-out (fold ensemble): "
              f"{fmt(hold_metrics)}")
        suffix = f"_{name}" if name else ""
        np.savez(out / f"probabilities{suffix}.npz", oof=oof, dev_labels=dev_y,
                 holdout=hold_proba, holdout_labels=hold_y)
        summary[label] = {"folds": fold_metrics, "oof": oof_metrics, "holdout": hold_metrics}
    selected = summary["selected"]
    json.dump({"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
               "folds": selected["folds"], "oof": selected["oof"], "holdout": selected["holdout"],
               "variants": {k: v for k, v in summary.items() if k != "selected"}},
              open(out / "metrics.json", "w"), indent=2)


def main():
    args = parse_args()
    cfg = dict(config.CNN, epochs=args.epochs, image_size=args.image_size,
               mix_prob=args.mix_prob, label_smoothing=args.label_smoothing,
               tta=not args.no_tta, extra_aug=args.extra_aug or config.CNN["extra_aug"],
               swa=args.swa, swa_start=args.swa_start,
               crop_min_scale=args.crop_min, cutmix_share=args.cutmix_share,
               tta_scales=tuple(args.tta_scales) if args.tta_scales else (1.0,))
    out = config.RESULTS_DIR / f"cnn_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    images, labels = load_images(config.DATA_PATH, config.LABELS_PATH)
    dev_x, hold_x, dev_y, hold_y = holdout_split(images, labels)

    if not args.merge:
        folds = [args.fold] if args.fold is not None else range(config.CV_FOLDS)
        for k in folds:
            run_fold(k, cfg, out, dev_x, dev_y, hold_x, no_aug=args.no_aug, swa=args.swa,
                     scales=args.tta_scales)
    if args.merge or args.fold is None:
        merge(cfg, out, dev_y, hold_y)


if __name__ == "__main__":
    main()
