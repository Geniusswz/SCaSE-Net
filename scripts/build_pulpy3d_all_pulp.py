"""Resample Pulpy3D's saved full tooth ROIs into its original 8192-point H5 format."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np

from build_all_pulp_dataset import POINT_COUNT, choose_points, save_json


SEED = 42
H5_NAME = "pulpy_2class_train.h5"


def update_digest(digest, points, labels):
    digest.update(points.astype("<f4", copy=False).tobytes())
    digest.update(labels.astype("<i8", copy=False).tobytes())


def copy_splits(source, output, rows):
    counts = {}
    for fold in range(5):
        used_indices, used_cases = set(), set()
        sizes = {}
        for split in ("train", "val", "test"):
            indices, cases = set(), set()
            with (source / f"fold_{fold}_{split}.csv").open(encoding="utf-8-sig", newline="") as file:
                for entry in csv.DictReader(file):
                    i = int(entry["sample_idx"])
                    if i < 0 or i >= len(rows) or i in indices:
                        raise ValueError(f"Invalid or duplicate index in fold {fold} {split}: {i}")
                    row = rows[i]
                    if any(entry[key] != row[key] for key in ("sample_id", "parent_case_id")):
                        raise ValueError(f"Pulpy3D split row does not match the original H5 order: {i}")
                    indices.add(i)
                    cases.add(entry["parent_case_id"])
            if used_indices & indices or used_cases & cases:
                raise ValueError(f"Pulpy3D fold {fold} repeats teeth or cases across splits.")
            used_indices.update(indices)
            used_cases.update(cases)
            sizes[split] = len(indices)
        if len(used_indices) != len(rows):
            raise ValueError(f"Pulpy3D fold {fold} does not cover every original tooth.")
        counts[str(fold)] = sizes
    shutil.copytree(source, output)
    return counts


def build(source, stage, splits=None):
    rows = json.loads((source / "dataset_summary.json").read_text(encoding="utf-8-sig"))
    sample_ids = {row["sample_id"] for row in rows}
    rois = source / "vis_npz"
    if len(sample_ids) != len(rows) or {p.stem for p in rois.glob("*.npz")} != sample_ids:
        raise ValueError("Pulpy3D ROI files and the original cohort summary disagree.")
    counts = np.asarray([row["num_full_pulp"] for row in rows])
    if not len(counts) or np.any((counts <= 0) | (counts > POINT_COUNT)):
        raise ValueError("A Pulpy3D ROI has no foreground or exceeds the fixed point budget.")

    expected = hashlib.sha256()
    path = stage / H5_NAME
    with h5py.File(path, "w") as output:
        data = output.create_dataset("data", (len(rows), POINT_COUNT, 4), dtype="f4",
                                     chunks=(1, POINT_COUNT, 4), compression="gzip", shuffle=True)
        target = output.create_dataset("label", (len(rows), POINT_COUNT), dtype="i8",
                                       chunks=(1, POINT_COUNT), compression="gzip", shuffle=True)
        output.attrs["sampling"] = "All annotated target-pulp voxels plus uniform background sampling."
        output.attrs["label_informed_sampling"] = True
        for i, row in enumerate(rows):
            name = row["sample_id"]
            with np.load(rois / f"{name}.npz", allow_pickle=False) as roi:
                xyz = roi["xyz_norm_full"]
                gray = roi["intensity_full"]
                labels = roi["label_full"]
                n = row["num_full_points"]
                if (roi["sample_id"].item() != name or roi["parent_case_id"].item() != row["parent_case_id"] or
                        xyz.shape != (n, 3) or gray.shape != (n,) or labels.shape != (n,) or
                        not np.isin(labels, (0, 1)).all()):
                    raise ValueError(f"Invalid original full ROI: {name}")
                mask = labels == 1
                foreground = np.flatnonzero(mask)
                if len(foreground) != row["raw_pulp_component_voxels"] or len(foreground) != counts[i]:
                    raise ValueError(f"Original annotated pulp count does not match the ROI: {name}")
                indices, padding = choose_points(mask, SEED + i)
                chosen = labels[indices].astype(np.int64, copy=False)
                if not np.array_equal(np.sort(indices[chosen == 1]), foreground):
                    raise ValueError(f"Foreground was lost or duplicated: {name}")
                points = np.column_stack((xyz[indices], gray[indices])).astype(np.float32, copy=False)
                if not np.isfinite(points).all():
                    raise ValueError(f"Non-finite point features: {name}")
                data[i], target[i] = points, chosen
                update_digest(expected, points, chosen)
            row.update(num_sampled_points=POINT_COUNT, num_sampled_pulp=len(foreground),
                       sampled_pulp_ratio=len(foreground) / POINT_COUNT, background_padding_points=padding,
                       sampling_seed=SEED + i)
            if (i + 1) % 300 == 0 or i + 1 == len(rows):
                print(f"Prepared {i + 1}/{len(rows)} Pulpy3D tooth ROIs", flush=True)

    actual = hashlib.sha256()
    with h5py.File(path, "r") as output:
        for i, (points, labels) in enumerate(zip(output["data"], output["label"])):
            if np.count_nonzero(labels) != counts[i]:
                raise ValueError(f"Stored foreground count differs for row {i}.")
            update_digest(actual, points, labels)
    if actual.digest() != expected.digest():
        raise ValueError("H5 data differ from the verified sampled point arrays.")

    save_json(stage / "dataset_summary.json", rows)
    with (stage / "dataset_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "status": "passed",
        "source": str(source.resolve()),
        "samples": len(rows),
        "cases": len({row["parent_case_id"] for row in rows}),
        "points_per_sample": POINT_COUNT,
        "data_shape": [len(rows), POINT_COUNT, 4],
        "label_shape": [len(rows), POINT_COUNT],
        "unique_pulp_voxels_verified": int(counts.sum()),
        "missing_pulp_voxels": 0,
        "max_pulp_voxels_per_sample": int(counts.max()),
        "background_padding_samples": sum(row["background_padding_points"] > 0 for row in rows),
        "label_informed_sampling": True,
        "verified_arrays_sha256": actual.hexdigest(),
    }
    if splits is not None:
        report["original_fold_counts"] = copy_splits(splits, stage / "splits", rows)
    save_json(stage / "quality_check.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original processed_multi_tooth_samples directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--splits", type=Path, help="Original Pulpy3D five-fold split CSV directory")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(prefix="pulpy3d-all-pulp-", dir=args.output.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        report = build(args.source, stage, args.splits)
        stage.rename(args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
