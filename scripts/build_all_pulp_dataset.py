"""Export the fixed ToothFairy3-S cohort with every annotated pulp voxel retained."""

import argparse
import csv
import gzip
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np


POINT_COUNT = 8192
SUFFIXES = {"train": "Tr", "val": "Val", "test": "Ts"}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_splits(root, metadata):
    splits = {}
    cases = set()
    for split in SUFFIXES:
        with (root / "splits" / f"fold_0_{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        split_cases = {row["parent_case_id"] for row in rows}
        if cases & split_cases:
            raise ValueError("A parent case occurs in more than one split.")
        cases.update(split_cases)
        for row in rows:
            idx = int(row["sample_idx"])
            source = metadata[idx]
            if idx in splits or any(row[key] != str(source[key]) for key in ("sample_id", "parent_case_id", "fdi")):
                raise ValueError(f"Invalid split record for sample {idx}.")
            splits[idx] = split
    if set(splits) != set(range(len(metadata))):
        raise ValueError("The splits do not cover the complete cohort.")
    return splits


def corrected_crop(archive, row, work):
    case = row["parent_case_id"]
    sources = (f"imagesTr/{case}_0000.nii.gz", f"labelsTr/{case}.nii.gz")
    paths = [work / "image.nii", work / "label.nii"]
    for entry, path in zip(sources, paths):
        with archive.open(entry) as member, gzip.GzipFile(fileobj=member) as source, path.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=8 * 1024**2)
    image, labels = (nib.load(path, mmap=False) for path in paths)
    if image.shape != labels.shape or not np.allclose(image.affine, labels.affine):
        raise ValueError(f"Source image and label are not aligned for {case}.")
    label_array = np.asanyarray(labels.dataobj)
    target = 100 + row["fdi"]
    positive = np.column_stack(np.where(label_array == target))
    if len(positive) != row["original_pulp_voxels"]:
        raise ValueError(f"Unexpected original pulp count for {row['sample_id']}.")
    lo = np.maximum(0, np.minimum(row["bbox_offset"], positive.min(axis=0) - 2))
    hi = np.minimum(image.shape, np.maximum(row["bbox_stop"], positive.max(axis=0) + 3))
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    voxels = np.asanyarray(image.dataobj[crop]).astype(np.float32)
    mask = label_array[crop] == target
    transform = np.eye(4)
    transform[:3, 3] = lo
    affine = image.affine @ transform
    return voxels, mask, lo, hi, affine


def load_crop(row, split, dense, archive, stage):
    name = row["sample_id"]
    if row["pulp_voxels_outside_roi"]:
        with tempfile.TemporaryDirectory(dir=stage) as temporary:
            image, mask, lo, hi, affine = corrected_crop(archive, row, Path(temporary))
        repairs = stage / "corrected_dense"
        repairs.mkdir(exist_ok=True)
        nib.save(nib.Nifti1Image(image, affine), repairs / f"{name}_0000.nii.gz")
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), repairs / f"{name}.nii.gz")
        return image, mask, lo, hi, affine

    suffix = SUFFIXES[split]
    image = nib.load(dense / f"images{suffix}" / f"{name}_0000.nii.gz")
    mask = nib.load(dense / f"labels{suffix}" / f"{name}.nii.gz")
    if image.shape != tuple(row["roi_shape"]) or image.shape != mask.shape or not np.allclose(image.affine, mask.affine):
        raise ValueError(f"Image and target mask are not aligned for {name}.")
    values = np.asanyarray(mask.dataobj)
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"Expected a binary pulp mask for {name}.")
    return image.get_fdata(dtype=np.float32), values == 1, np.array(row["bbox_offset"]), np.array(row["bbox_stop"]), image.affine


def choose_points(mask, seed):
    foreground = np.flatnonzero(mask)
    background = np.flatnonzero(~mask)
    budget = POINT_COUNT - len(foreground)
    if budget < 0 or (budget > 0 and not len(background)):
        raise ValueError("Cannot fit every foreground voxel into the fixed point budget.")
    rng = np.random.default_rng(seed)
    selected_background = rng.choice(background, size=min(len(background), budget), replace=False)
    padding = budget - len(selected_background)
    if padding:
        selected_background = np.concatenate((selected_background, rng.choice(background, size=padding, replace=True)))
    selected = np.concatenate((foreground, selected_background))
    rng.shuffle(selected)
    return selected, padding


def build(source, dense, archive_path, stage):
    rows = json.loads((source / "sample_metadata.json").read_text(encoding="utf-8-sig"))
    if [row["sample_idx"] for row in rows] != list(range(len(rows))):
        raise ValueError("Original metadata must be ordered by sample index.")
    splits = read_splits(source, rows)
    out = stage / "toothfairy3_S_all_pulp_8192.h5"
    metadata = []
    with h5py.File(out, "w") as h5, zipfile.ZipFile(archive_path) as archive:
        options = {"compression": "gzip", "shuffle": True}
        points = h5.create_dataset("data", (len(rows), POINT_COUNT, 4), dtype="f4", chunks=(1, POINT_COUNT, 4), **options)
        labels = h5.create_dataset("label", (len(rows), POINT_COUNT), dtype="i8", chunks=(1, POINT_COUNT), **options)
        voxel_indices = h5.create_dataset("voxel_index", (len(rows), POINT_COUNT, 3), dtype="i4",
                                         chunks=(1, POINT_COUNT, 3), **options)
        h5.attrs["sampling"] = "All annotated target-pulp voxels plus uniform background sampling. Label-informed in all splits."
        for idx, row in enumerate(rows):
            split = splits[idx]
            gray, mask, lo, hi, affine = load_crop(row, split, dense, archive, stage)
            if not np.isfinite(gray).all() or mask.sum() != row["original_pulp_voxels"]:
                raise ValueError(f"Missing annotated pulp or invalid intensities for {row['sample_id']}.")
            selected, padding = choose_points(mask, row["sampling_seed"])
            local = np.column_stack(np.unravel_index(selected, mask.shape))
            sampled_labels = mask.ravel()[selected]
            if not np.array_equal(np.sort(selected[sampled_labels]), np.flatnonzero(mask)):
                raise ValueError(f"Omitted or duplicated foreground for {row['sample_id']}.")

            if row["pulp_voxels_outside_roi"]:
                p1, p99 = np.percentile(gray, [1, 99])
                clipped = np.clip(gray, p1, p99)
                stats = {"p1": float(p1), "p99": float(p99), "mean": float(clipped.mean()), "std": float(clipped.std())}
            else:
                stats = row["intensity_stats"]
            intensity = (np.clip(gray.ravel()[selected], stats["p1"], stats["p99"]) - stats["mean"]) / max(stats["std"], 1e-8)
            spacing = np.asarray(row["spacing"], dtype=np.float64)
            center = (np.asarray(mask.shape) - 1) * spacing / 2
            scale = float(np.linalg.norm(center))
            xyz = (local * spacing - center) / scale
            points[idx] = np.column_stack((xyz, intensity))
            labels[idx] = sampled_labels
            voxel_indices[idx] = local + lo
            metadata.append({**row, "split": split, "bbox_offset": lo.tolist(), "bbox_stop": hi.tolist(),
                             "roi_shape": list(mask.shape), "num_full_points": int(mask.size),
                             "num_full_pulp": int(mask.sum()), "num_sampled_pulp": int(sampled_labels.sum()),
                             "pulp_voxels_outside_roi": 0, "roi_pulp_coverage": 1.0,
                             "center_local_mm": center.tolist(), "scale_mm": scale, "intensity_stats": stats,
                             "crop_affine": affine.tolist(), "background_padding_points": padding,
                             "sampling_replacement": bool(padding), "roi_repaired_from_original": bool(row["pulp_voxels_outside_roi"]),
                             "strategy": "all_target_pulp_plus_uniform_background"})
            if (idx + 1) % 150 == 0 or idx + 1 == len(rows):
                print(f"Exported {idx + 1}/{len(rows)} ROIs", flush=True)
    shutil.copytree(source / "splits", stage / "splits")
    shutil.copy2(source / "case_split_plan.json", stage / "case_split_plan.json")
    save_json(stage / "sample_metadata.json", metadata)
    return out, metadata


def verify(path, metadata, dense, stage):
    summary = {}
    total_positive = 0
    repaired = []
    with h5py.File(path, "r") as h5:
        if h5["data"].shape != (len(metadata), POINT_COUNT, 4):
            raise ValueError("Unexpected H5 data shape.")
        for idx, row in enumerate(metadata):
            name = row["sample_id"]
            split = row["split"]
            folder = dense / f"labels{SUFFIXES[split]}"
            if row["roi_repaired_from_original"]:
                folder = stage / "corrected_dense"
                repaired.append(name)
            mask = np.asanyarray(nib.load(folder / f"{name}.nii.gz").dataobj) == 1
            local = h5["voxel_index"][idx] - np.asarray(row["bbox_offset"])
            flat = np.ravel_multi_index(tuple(local.T), mask.shape)
            labels = h5["label"][idx]
            positive = np.sort(flat[labels == 1])
            if not np.isfinite(h5["data"][idx]).all() or not np.array_equal(labels, mask.ravel()[flat]):
                raise ValueError(f"Misaligned point features or labels in {name}.")
            if not np.array_equal(positive, np.flatnonzero(mask)) or len(positive) != row["original_pulp_voxels"]:
                raise ValueError(f"Foreground index verification failed for {name}.")
            stats = summary.setdefault(split, {"rois": 0, "original_pulp": 0, "sampled_unique_pulp": 0})
            stats["rois"] += 1
            stats["original_pulp"] += row["original_pulp_voxels"]
            stats["sampled_unique_pulp"] += len(positive)
            total_positive += len(positive)
    return {"status": "passed", "rois": len(metadata), "points_per_roi": POINT_COUNT,
            "unique_pulp_voxels_verified": total_positive, "missing_pulp_voxels": 0,
            "split_counts": summary, "repaired_rois": repaired,
            "background_padding_rois": sum(row["background_padding_points"] > 0 for row in metadata),
            "label_informed_point_sampling": True, "scope": "Existing ToothFairy3 S v2 inclusion and case split",
            "dense_label_root": str(dense.resolve())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dense", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(prefix="all-pulp-stage-", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "data"
        stage.mkdir()
        path, metadata = build(args.source, args.dense, args.archive, stage)
        report = verify(path, metadata, args.dense, stage)
        save_json(stage / "quality_check.json", report)
        stage.rename(args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
