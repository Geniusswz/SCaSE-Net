"""Score aligned reference labels and model probabilities at a locked threshold."""

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--threshold", required=True, type=float)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    with np.load(args.predictions) as data:
        truth = data["truth"].astype(bool)
        probability = data["prob"]
        coordinates = data["coordinates"]
        thin = data["thin"].astype(bool)
        groups, scales = data["groups"], data["scales"]
        if (probability.shape != truth.shape or thin.shape != truth.shape
                or coordinates.shape != (*truth.shape, 3)
                or groups.shape != (len(truth),) or scales.shape != (len(truth),)):
            parser.error("Prediction, reference, coordinates and case metadata must align.")
        if not len(truth) or not truth.any(axis=1).all() or (thin & ~truth).any():
            parser.error("Each sample requires foreground, and thin points must belong to the foreground.")
        if not (np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()):
            parser.error("Probabilities must be finite and between 0 and 1.")
        summary, _ = evaluate(probability, truth, args.threshold, coordinates, thin, groups, scales)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
