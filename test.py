"""Evaluate the saved campus-scene model.

    python test.py --data path/to/data.npy --labels path/to/labels.npy          # easy set
    python test.py --data path/to/data.npy --labels path/to/labels.npy --hard   # allows -1

Data must be in the same format as the training set (N x 224*224*3 uint8, or N x 224 x 224 x 3).
Outputs predicted labels and confidence scores (saved to predictions.csv) and, if labels are
given, the weighted F1-score.
"""

import argparse

import numpy as np
from sklearn.metrics import f1_score

import config
from src.data import load_images
from src.ensemble import SceneClassifier


def test(data_path, labels_path=None, hard=False, model_dir=config.MODEL_DIR,
         output_csv="predictions.csv"):
    """Predict labels (0-4, or -1 for unknown when hard=True) and confidence scores.

    Returns (predicted_labels, confidences, weighted_f1). weighted_f1 is None without labels.
    """
    images, labels = load_images(data_path, labels_path)
    classifier = SceneClassifier(model_dir)
    predictions, confidences = classifier.predict(images, allow_unknown=hard)
    score = None
    if labels is not None:
        score = f1_score(labels, predictions, average="weighted")
        print(f"Weighted F1-score: {score:.4f}  (accuracy {np.mean(labels == predictions):.4f})")
    if output_csv:
        np.savetxt(output_csv, np.column_stack([np.arange(len(predictions)), predictions,
                                                confidences]),
                   delimiter=",", header="index,predicted_label,confidence",
                   fmt=["%d", "%d", "%.4f"], comments="")
        print(f"Predictions written to {output_csv}")
    return predictions, confidences, score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=config.DATA_PATH)
    parser.add_argument("--labels", default=None)
    parser.add_argument("--hard", action="store_true", help="enable unknown (-1) predictions")
    parser.add_argument("--models", default=config.MODEL_DIR)
    parser.add_argument("--out", default="predictions.csv")
    args = parser.parse_args()
    test(args.data, args.labels, args.hard, args.models, args.out)
