"""Build dense Pulpy3D tooth exports from the original scans and a study split."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np

from build_all_pulp_dataset import save_json
from pulpy_roi_geometry import (
    build_complete_tooth_from_image,
    crop_roi,
    get_bbox,
    get_pulp_components,
    keep_largest_connected_component,
    normalize_intensity,
    normalize_xyz,
    volume_to_points,
)


def read_study_rows(split_dir):
    rows = []
    groups = set()
    for part in ("train", "val", "test"):
        with (split_dir / f"fold_0_{part}.csv").open(encoding="utf-8-sig", newline="") as file:
            partition = list(csv.DictReader(file))
        partition_groups = {row["parent_case_id"] for row in partition}
        if groups & partition_groups:
            raise ValueError("A source group occurs in two study partitions.")
        groups.update(partition_groups)
        rows.extend(partition)
    rows.sort(key=lambda row: int(row["sample_idx"]))
    if [int(row["sample_idx"]) for row in rows] != list(range(len(rows))):
        raise ValueError("The study split must cover each sample index exactly once.")
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("The study split must identify a nonempty, unique set of tooth samples.")
    return rows


def find_source_scans(root, groups):
    exact = defaultdict(list)
    suffix = defaultdict(list)
    for scan in sorted(root.rglob("data.nii.gz")):
        case = scan.parent
        if (case / "gt_pulp.nii.gz").is_file():
            exact[f"{case.parent.name}_{case.name}"].append(scan)
            suffix[case.name].append(scan)
    found = {}
    for group in groups:
        candidates = exact[group] or suffix[group.rsplit("_", 1)[-1]]
        if len(candidates) != 1:
            raise ValueError(f"Expected one raw Pulpy3D scan with a pulp mask for {group}.")
        found[group] = candidates[0]
    return found


def export_tooth(image, pulp, spacing, scan_path, row, npz_folder):
    tooth, _ = build_complete_tooth_from_image(image, pulp)
    tooth = keep_largest_connected_component((tooth > 0) | pulp)
    lo, hi = get_bbox(tooth, margin=8)
    image_roi = crop_roi(image, lo, hi)
    tooth_roi = crop_roi(tooth, lo, hi)
    pulp_roi = crop_roi(pulp & tooth, lo, hi)
    normalized, intensity = normalize_intensity(image_roi, tooth_roi)
    points, labels, _ = volume_to_points(normalized, tooth_roi, pulp_roi, spacing)
    count = int(labels.sum())
    if len(labels) < 1024 or count != int(pulp.sum()) or not .001 <= count / len(labels) <= .20:
        raise ValueError(f"Rebuilt ROI does not meet the study criteria for {row['sample_id']}.")
    points, center, scale = normalize_xyz(points)
    np.savez_compressed(
        npz_folder / f"{row['sample_id']}.npz",
        sample_id=row["sample_id"], parent_case_id=row["parent_case_id"],
        xyz_norm_full=points[:, :3], intensity_full=points[:, 3], label_full=labels,
    )
    return {
        "sample_id": row["sample_id"],
        "parent_case_id": row["parent_case_id"],
        "image_path": str(scan_path.resolve()),
        "spacing": [float(step) for step in spacing],
        "bbox_min": lo.tolist(),
        "bbox_max": hi.tolist(),
        "num_full_points": len(labels),
        "num_full_pulp": count,
        "raw_pulp_component_voxels": count,
        "center": center.tolist(),
        "scale": float(scale),
        "clip_p1": intensity["clip_p1"],
        "clip_p99": intensity["clip_p99"],
        "intensity_mu": intensity["mu"],
        "intensity_sigma": intensity["sigma"],
    }


def build(root, split_dir, stage):
    study_rows = read_study_rows(split_dir)
    groups = defaultdict(list)
    for row in study_rows:
        groups[row["parent_case_id"]].append(row)
    scans = find_source_scans(root, groups)
    roi_folder = stage / "vis_npz"
    roi_folder.mkdir()
    metadata = [None] * len(study_rows)
    for group, targets in groups.items():
        scan_path = scans[group]
        scan = nib.load(scan_path)
        annotation = nib.load(scan_path.with_name("gt_pulp.nii.gz"))
        spacing = scan.header.get_zooms()[:3]
        if scan.shape != annotation.shape or not np.allclose(scan.affine, annotation.affine):
            raise ValueError(f"Image and pulp grids differ for {group}.")
        image = scan.get_fdata(caching="unchanged")
        annotation_data = annotation.get_fdata(caching="unchanged") > 0
        components = get_pulp_components(annotation_data, min_size=20)
        for row in targets:
            prefix, gap, number = row["sample_id"].rpartition("_tooth")
            if not gap or prefix != group or not number.isdigit() or not 1 <= int(number) <= len(components):
                raise ValueError(f"Source pulp components do not match {row['sample_id']}.")
            _, pulp, _ = components[int(number) - 1]
            index = int(row["sample_idx"])
            metadata[index] = export_tooth(image, pulp > 0, spacing, scan_path, row, roi_folder)
    save_json(stage / "dataset_summary.json", metadata)
    print(f"Prepared {len(metadata)} Pulpy3D tooth ROIs from {len(scans)} source groups.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Extracted Pulpy3D dataset containing source case folders")
    parser.add_argument("output", type=Path)
    parser.add_argument("--splits", type=Path, required=True, help="Directory containing the original study folds")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pulpy-rois-", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "rois"
        stage.mkdir()
        build(args.raw, args.splits, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
