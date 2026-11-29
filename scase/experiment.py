"""Train and test the SCaSE-Net variants on a source-grouped split."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .metrics import evaluate, paired
from .preprocessing import POINT_COUNT, coordinate_encoding
from .training import ARMS, CONFIG, SEED, augment_pointcloud, fit, make_arm, make_dataloader
from .training import set_deterministic, set_seed, validate, write_json

TABLE2_ARMS = ("B_RP", "RS_center", "B_RS")
SPECTRAL_ARMS = ("B_S", "B_RS", "RS_center")


class FixedPoints:
    def __init__(self, points, truth, context, thin, cache, indices, arm, training):
        self.points = points
        self.truth = truth
        self.context = context
        self.thin = thin
        self.cache = cache
        self.indices = indices
        self.arm = arm
        self.training = training

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        points = self.points[index].copy()
        context = self.context[index]
        if self.arm == "RS_center":
            context = context.copy()
            context[:, 1:] = 0
        if self.arm in SPECTRAL_ARMS:
            with np.load(self.cache / f"{index}.npz") as features:
                spectral = features["hks"]
        elif self.arm == "B_RP":
            spectral = coordinate_encoding(points[:, :3])
        else:
            spectral = np.zeros((POINT_COUNT, CONFIG["spectral_channels"]), np.float32)
        if self.training:
            points = augment_pointcloud(points)
        return dict(points=points, labels=self.truth[index].astype(np.int64),
                    spectral=spectral, context=context, thin=self.thin[index])


def read_splits(folder, fold, records):
    splits = {}
    groups = {}
    for split in ("train", "val", "test"):
        with (folder / f"fold_{fold}_{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        splits[split] = [int(row["sample_idx"]) for row in rows]
        groups[split] = set()
        for i, row in zip(splits[split], rows):
            sample = records[i]
            if any(sample[key] != row[key] for key in ("sample_id", "parent_case_id")):
                raise ValueError(f"Split and metadata disagree at row {i}.")
            groups[split].add(row["parent_case_id"])
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("A source group occurs in more than one partition.")
    if sorted(i for partition in splits.values() for i in partition) != list(range(len(records))):
        raise ValueError("Each metadata row must appear exactly once in the split.")
    return splits


def lock_threshold(probability, truth):
    """Choose the first maximum of the validation hybrid score on the paper's grid."""
    curve = {}
    for threshold in np.arange(.10, .50 + 1e-8, .05):
        pred = probability >= threshold
        tp = (pred & truth).sum(1)
        total = pred.sum(1) + truth.sum(1)
        dice = 2 * tp / (total + 1e-10)
        iou = tp / (total - tp + 1e-10)
        curve[float(threshold)] = float(.7 * dice.mean() + .3 * iou.mean())
    threshold = max(curve, key=curve.get)
    return threshold, curve[threshold]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=TABLE2_ARMS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires PyTorch with CUDA and the PVCNN CUDA build tools.")
    from .model import NewPVCNN

    args.output.mkdir(parents=True)
    records = json.loads(args.metadata.read_text(encoding="utf-8-sig"))
    splits = read_splits(args.splits, args.fold, records)
    with h5py.File(args.points, "r") as source:
        points = source["data"][:]
        truth = source["label"][:].astype(bool)
    if points.shape != (len(records), POINT_COUNT, 4) or truth.shape != points.shape[:2]:
        raise ValueError("Point or label dimensions do not match the fixed-point protocol.")
    if not truth.any(axis=1).all():
        raise ValueError("Every sample must contain reference foreground for the paper protocol.")
    context = np.empty((*truth.shape, 19), dtype=np.float32)
    thin = np.empty(truth.shape, dtype=bool)
    for index in range(len(records)):
        with np.load(args.features / f"{index}.npz") as features:
            context[index], thin[index] = features["context"], features["thin"]
    write_json(args.output / "protocol.json",
               dict(fold=args.fold, arms=args.arms, seed=SEED, epochs=30, model=CONFIG,
                    sampling_uses_reference=True, splits={key: len(value) for key, value in splits.items()}))
    set_deterministic()
    torch.set_num_threads(2)
    set_seed(SEED)
    initial = dict(model_kwargs=CONFIG, state_dict=NewPVCNN(**CONFIG).state_dict())
    test = splits["test"]
    groups = np.array([records[i]["parent_case_id"] for i in test])
    scales = np.array([records[i]["scale_mm"] if "scale_mm" in records[i] else records[i]["scale"]
                       for i in test])
    summaries, tooth_metrics = {}, {}
    for arm in args.arms:
        model = make_arm(NewPVCNN, initial, arm)
        set_seed(SEED)
        loaders = {
            split: make_dataloader(
                FixedPoints(points, truth, context, thin, args.features, indices, arm, split == "train"),
                batch_size=4 if split == "train" else 2, shuffle=split == "train",
                num_workers=args.workers, drop_last=split == "train",
            )
            for split, indices in splits.items()
        }
        folder = args.output / arm
        fit(model, loaders["train"], loaders["val"], folder, 30)
        model.load_state_dict(torch.load(folder / "best.pth", map_location="cpu", weights_only=True))
        val_prob, val_truth = validate(model, loaders["val"], "native")
        np.testing.assert_array_equal(val_truth, truth[splits["val"]])
        threshold, validation_score = lock_threshold(val_prob, val_truth)
        write_json(folder / "threshold.json", dict(threshold=threshold, validation_hybrid=validation_score))
        prediction, test_truth = validate(model, loaders["test"], "native")
        np.testing.assert_array_equal(test_truth, truth[test])
        summaries[arm], tooth_metrics[arm] = evaluate(
            prediction, test_truth, threshold, points[test, :, :3], thin[test], groups, scales)
        np.savez_compressed(folder / "predictions.npz", prob=prediction, truth=test_truth,
                            coordinates=points[test, :, :3], thin=thin[test], groups=groups, scales=scales)
        write_json(folder / "test.json", summaries[arm])
        del model, loaders

    membership = (np.unique(groups)[:, None] == groups).astype(int)
    n = len(membership)
    bootstrap = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=10000)
    contrasts = {}
    if "B_RS" in tooth_metrics:
        for arm in tooth_metrics.keys() - {"B_RS"}:
            contrasts[arm] = {}
            for key in ("dice", "thin_recall", "assd", "fp_per_tooth"):
                difference = tooth_metrics["B_RS"][key] - tooth_metrics[arm][key]
                if np.isfinite(difference).any():
                    contrasts[arm][key] = paired(difference, membership, bootstrap)
    write_json(args.output / "summary.json", dict(models=summaries, dual_minus=contrasts))


if __name__ == "__main__":
    main()
