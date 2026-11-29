"""Rebuild the ToothFairy3 S study ROIs and its source-grouped validation split."""

import argparse
import csv
import gzip
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

import nibabel as nib
import numpy as np
from scipy.ndimage import find_objects

from build_all_pulp_dataset import SUFFIXES, save_json

SEED = 42


def split_plan(records):
    groups = sorted({row["parent_case_id"] for row in records})
    if len(groups) != 50:
        raise ValueError(f"The study used 50 eligible Set S groups, but the archive produced {len(groups)}.")
    order = np.random.default_rng(SEED).permutation(groups).tolist()
    return {
        "seed": SEED, "unit": "parent_case_id",
        "test": order[:10], "val": order[10:15], "train": order[15:],
        "selection": "all Set-S cases with annotated qualifying teeth; split fixed before training",
    }


def export_case(case, image_path, label_path, dense):
    image = nib.load(image_path, mmap=False)
    annotation = nib.load(label_path, mmap=False)
    if image.shape != annotation.shape or not np.allclose(image.affine, annotation.affine):
        raise ValueError(f"Image and annotation grids differ for {case}.")
    labels = np.asanyarray(annotation.dataobj)
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Expected integer segmentation labels for {case}.")
    boxes = find_objects(labels, max_label=48)
    counts = np.bincount(labels.ravel(), minlength=149)
    spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)

    records = []
    for fdi in (10 * quadrant + tooth for quadrant in range(1, 5) for tooth in range(1, 9)):
        tooth_box = boxes[fdi - 1]
        foreground = int(counts[100 + fdi])
        if tooth_box is None or foreground < 20:
            continue
        lo = [max(0, limit.start - 2) for limit in tooth_box]
        hi = [min(size, limit.stop + 2) for size, limit in zip(labels.shape, tooth_box)]
        crop = tuple(slice(start, stop) for start, stop in zip(lo, hi))
        raw = np.asarray(image.dataobj[crop], dtype=np.float32)
        mask = labels[crop] == 100 + fdi
        retained = int(mask.sum())
        if not np.isfinite(raw).all():
            raise ValueError(f"Nonfinite CBCT intensities for {case}, tooth {fdi}.")
        p1, p99 = np.percentile(raw, (1, 99))
        clipped = np.clip(raw, p1, p99)
        transform = np.eye(4)
        transform[:3, 3] = lo
        affine = image.affine @ transform
        name = f"{case}_tooth{fdi:02d}"
        nib.save(nib.Nifti1Image(raw, affine), dense / f"{name}_0000.nii.gz")
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), dense / f"{name}.nii.gz")
        records.append({
            "sample_id": name, "parent_case_id": case, "fdi": fdi,
            "roi_shape": list(raw.shape), "bbox_offset": lo, "bbox_stop": hi,
            "num_full_pulp": retained, "original_pulp_voxels": foreground,
            "pulp_voxels_outside_roi": foreground - retained,
            "sampling_seed": SEED + int(case.rsplit("_", 1)[-1]) * 100 + fdi,
            "spacing": spacing.tolist(),
            "intensity_stats": {
                "p1": float(p1), "p99": float(p99),
                "mean": float(clipped.mean()), "std": float(clipped.std()),
            },
        })
    return records


def build(archive_path, stage):
    source = stage / "source"
    dense = stage / "dense"
    (source / "splits").mkdir(parents=True)
    for suffix in SUFFIXES.values():
        (dense / f"images{suffix}").mkdir(parents=True)
        (dense / f"labels{suffix}").mkdir(parents=True)
    records = []
    with zipfile.ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=stage) as temporary:
        private = Path(temporary)
        staging = private / "dense"
        staging.mkdir()
        suffix = "_0000.nii.gz"
        image_names = sorted(
            name for name in archive.namelist()
            if name.startswith("imagesTr/ToothFairy3S_") and name.endswith(suffix)
        )
        for image_member in image_names:
            case = PurePosixPath(image_member).name[:-len(suffix)]
            paths = (private / "image.nii", private / "labels.nii")
            for member, path in zip((image_member, f"labelsTr/{case}.nii.gz"), paths):
                with archive.open(member) as compressed, gzip.GzipFile(fileobj=compressed) as stream, path.open("wb") as output:
                    shutil.copyfileobj(stream, output, 8 * 1024**2)
            records.extend(export_case(case, *paths, staging))

        records.sort(key=lambda row: row["sample_id"])
        plan = split_plan(records)
        if len(records) != 1062:
            raise ValueError(f"The study used 1,062 Set S teeth, but the archive produced {len(records)}.")
        group_to_split = {group: part for part in SUFFIXES for group in plan[part]}
        partitions = {part: [] for part in SUFFIXES}
        for index, row in enumerate(records):
            row["sample_idx"] = index
            part = group_to_split[row["parent_case_id"]]
            partitions[part].append(row)
            suffix = SUFFIXES[part]
            name = row["sample_id"]
            (staging / f"{name}_0000.nii.gz").replace(dense / f"images{suffix}" / f"{name}_0000.nii.gz")
            (staging / f"{name}.nii.gz").replace(dense / f"labels{suffix}" / f"{name}.nii.gz")

    save_json(source / "sample_metadata.json", records)
    save_json(source / "case_split_plan.json", plan)
    fields = ("sample_idx", "sample_id", "parent_case_id", "fdi")
    for part, rows in partitions.items():
        with (source / "splits" / f"fold_0_{part}.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Prepared {len(records)} ToothFairy3 S tooth ROIs and regenerated fold 0.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official ToothFairy3 ZIP containing imagesTr/ and labelsTr/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tf3-rois-", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "rois"
        stage.mkdir()
        build(args.archive, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
