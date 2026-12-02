"""Choose the CNN/SVM fusion rule and the unknown threshold on out-of-fold predictions.

    python -m src.experiments.fusion --cnn base --svm hand_hogpca256_bovw
    python -m src.experiments.fusion --cnn swa --variant swa_ms        # a cnn_cv variant
    python -m src.experiments.fusion --rule linear                     # deploy the linear rule

Compares the CNN alone, the SVM alone, the linear rule (one weight) and the logistic-regression
stacker. Stacker scores on the development set are cross-validated (each image is predicted by
a stacker that was not fit on it), so they are comparable to the CNN/SVM out-of-fold scores.
The held-out set is only used to report results of choices already made.

Writes results/fusion_<cnn>[_<variant>]_<svm>.json and config.SELECTED_FUSION, which
`python train.py --finalize` copies into models/fusion.json.
"""

import argparse
import json

import numpy as np

import config
from src.ensemble import Stacker, fuse, tune_fusion_weight, unknown_threshold, unknown_score
from src.metrics import fmt, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", default="base")
    parser.add_argument("--variant", default=None,
                        help="cnn_cv inference variant, e.g. swa_ms (default: probabilities.npz)")
    parser.add_argument("--svm", default="hand_hogpca256_bovw")
    parser.add_argument("--rule", choices=("linear", "stack"), default=config.FUSION["rule"])
    parser.add_argument("--keep-rate", type=float, default=config.FUSION["unknown_keep_rate"])
    parser.add_argument("--score", default=config.FUSION["unknown_score"],
                        choices=("msp", "neg_entropy", "margin"))
    parser.add_argument("--no-select", action="store_true",
                        help="only report; do not overwrite config.SELECTED_FUSION")
    args = parser.parse_args()
    suffix = f"_{args.variant}" if args.variant else ""
    cnn = np.load(config.RESULTS_DIR / f"cnn_{args.cnn}" / f"probabilities{suffix}.npz")
    svm = np.load(config.RESULTS_DIR / "svm_cv" / f"{args.svm}.npz")
    assert (cnn["dev_labels"] == svm["dev_labels"]).all()
    y, hy = cnn["dev_labels"], cnn["holdout_labels"]

    weight, curve = tune_fusion_weight(cnn["oof"], svm["oof"], y)
    stacker = Stacker(config.FUSION["stack_C"])
    stack_oof = stacker.cross_val_proba(cnn["oof"], svm["oof"], y)
    stacker.fit(cnn["oof"], svm["oof"], y)
    fused = {
        "linear": (fuse(cnn["oof"], svm["oof"], weight), fuse(cnn["holdout"], svm["holdout"], weight)),
        "stack": (stack_oof, stacker.predict_proba(cnn["holdout"], svm["holdout"])),
    }
    rows = {"cnn": (cnn["oof"], cnn["holdout"]), "svm": (svm["oof"], svm["holdout"]),
            f"linear(w={weight:.2f})": fused["linear"], "stack": fused["stack"]}
    results = {}
    for name, (o, h) in rows.items():
        results[name] = {"oof": summarize(y, o.argmax(1)), "holdout": summarize(hy, h.argmax(1))}
        print(f"{name:14s} CV {fmt(results[name]['oof'])} | holdout {fmt(results[name]['holdout'])}")
    print("(linear CV is optimistic: its weight was picked on the same OOF predictions)")
    print("weight curve (w, OOF wF1):", " ".join(f"{w:.2f}:{f:.3f}" for w, f in curve))

    oof_sel, hold_sel = fused[args.rule]
    tau = unknown_threshold(oof_sel, args.keep_rate, args.score)
    kept = (unknown_score(hold_sel, args.score) >= tau).mean()
    print(f"deploying rule={args.rule}; unknown score={args.score} threshold={tau:.4f} "
          f"(keep rate {args.keep_rate}; keeps {kept:.1%} of held-out known images)")

    selected = {"fusion_rule": args.rule, "cnn_weight": weight, "stacker": stacker.to_dict(),
                "unknown_score": args.score, "unknown_threshold": tau,
                "unknown_keep_rate": args.keep_rate,
                "source": {"cnn": args.cnn, "variant": args.variant, "svm": args.svm}}
    out = config.RESULTS_DIR / f"fusion_{args.cnn}{suffix}_{args.svm}.json"
    json.dump(dict(selected, curve=curve, results=results), open(out, "w"), indent=2)
    if not args.no_select:
        json.dump(selected, open(config.SELECTED_FUSION, "w"), indent=2)
        print(f"wrote {config.SELECTED_FUSION.relative_to(config.PROJECT_ROOT)} "
              "(used by train.py --finalize)")


if __name__ == "__main__":
    main()
