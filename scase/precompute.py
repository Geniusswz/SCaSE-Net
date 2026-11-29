"""Create aligned HKS and CBCT context caches from a fixed point dataset."""

import argparse
from collections import defaultdict
import json
from pathlib import Path, PureWindowsPath

import h5py
import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from .preprocessing import POINT_COUNT, descriptors, hks_encoding, thin_points


def image_path(value, image_root, strip_parts):
    if image_root is None:
        return Path(value)
    path = PureWindowsPath(value) if "\\" in value or PureWindowsPath(value).drive else Path(value)
    parts = path.parts[int(bool(path.anchor)) + strip_parts:]
    return image_root.joinpath(*parts)


def read_tooth(points, labels, row, volume):
    crop = volume[tuple(slice(lo, hi) for lo, hi in zip(row["bbox_min"], row["bbox_max"]))].astype(np.float64)
    clipped = np.clip(crop, row["clip_p1"], row["clip_p99"])
    gray = ((clipped - row["intensity_mu"]) / row["intensity_sigma"]).astype(np.float32)
    voxel_xy = (points[:, :3].astype(np.float64) * row["scale"] + row["center"]) / row["spacing"]
    xyz = np.rint(voxel_xy).astype(np.int64)
    if (np.max(np.abs(voxel_xy - xyz)) >= 1e-3 or (xyz < 0).any()
            or (xyz >= gray.shape).any()):
        raise ValueError("Sampled coordinates do not match the CBCT crop.")
    np.testing.assert_allclose(gray[tuple(xyz.T)], points[:, 3], atol=1e-5, rtol=0)
    if len(np.unique(xyz[labels], axis=0)) != row["num_full_pulp"] or labels.sum() != row["num_full_pulp"]:
        raise ValueError("Sampled foreground does not match the full reference foreground count.")
    return descriptors(gray, xyz), thin_points(xyz, labels, gray.shape)


def read_toothfairy(points, labels, voxel_index, row, dense, corrected):
    name = row["sample_id"]
    suffix = {"train": "Tr", "val": "Val", "test": "Ts"}[row["split"]]
    if row["roi_repaired_from_original"]:
        images = masks = corrected
    else:
        images, masks = dense / f"images{suffix}", dense / f"labels{suffix}"
    gray = nib.load(images / f"{name}_0000.nii.gz").get_fdata(dtype=np.float32)
    mask = np.asarray(nib.load(masks / f"{name}.nii.gz").dataobj) == 1
    stats = row["intensity_stats"]
    gray = (np.clip(gray, stats["p1"], stats["p99"]) - stats["mean"]) / max(stats["std"], 1e-8)
    xyz = voxel_index - np.asarray(row["bbox_offset"])
    if mask.shape != gray.shape or gray.shape != tuple(row["roi_shape"]):
        raise ValueError("ToothFairy3 image and mask shapes do not match the recorded crop.")
    if (xyz < 0).any() or (xyz >= gray.shape).any():
        raise ValueError("ToothFairy3 voxel indices fall outside the recorded crop.")
    idx = tuple(xyz.T)
    np.testing.assert_array_equal(mask[idx], labels)
    np.testing.assert_allclose(gray[idx], points[:, 3], atol=1e-5, rtol=0)
    if mask.sum() != row["num_full_pulp"]:
        raise ValueError("ToothFairy3 reference mask does not match the recorded foreground count.")
    thin = mask & (maximum_filter(distance_transform_edt(mask), size=5) <= 1.5)
    return descriptors(gray, xyz), thin[idx]


def save_features(target, index, points, context, thin, hks_channels):
    hks = hks_encoding(points[:, :3], index, hks_channels)
    temporary = target.with_suffix(".partial.npz")
    np.savez(temporary, context=context, thin=thin, hks=hks)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--strip-image-parts", type=int, default=0)
    parser.add_argument("--hks-channels", type=int, default=8)
    parser.add_argument("--toothfairy-dense", type=Path,
                        help="Use ToothFairy3 S cropped volumes under this directory.")
    parser.add_argument("--toothfairy-corrected", type=Path,
                        help="Override the corrected_dense directory next to ToothFairy3 metadata.")
    args = parser.parse_args()
    records = json.loads(args.metadata.read_text(encoding="utf-8-sig"))
    args.output.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.points, "r") as sample:
        if sample["data"].shape != (len(records), POINT_COUNT, 4):
            raise ValueError("The point array must have shape (number of metadata rows, 8192, 4).")
        if args.toothfairy_dense is not None:
            corrected = args.toothfairy_corrected or args.metadata.parent / "corrected_dense"
            for index, row in enumerate(records):
                if row["sample_idx"] != index:
                    raise ValueError("ToothFairy3 metadata order does not match the HDF5 sample indices.")
                target = args.output / f"{index}.npz"
                if target.exists():
                    continue
                points = sample["data"][index]
                labels = sample["label"][index].astype(bool)
                context, thin = read_toothfairy(
                    points, labels, sample["voxel_index"][index], row, args.toothfairy_dense, corrected)
                save_features(target, index, points, context, thin, args.hks_channels)
            return

        cases = defaultdict(list)
        for index, row in enumerate(records):
            cases[row["image_path"]].append((index, row))
        for path, rows in cases.items():
            pending = [(index, row) for index, row in rows if not (args.output / f"{index}.npz").exists()]
            if not pending:
                continue
            volume = np.asanyarray(nib.load(image_path(path, args.image_root, args.strip_image_parts)).dataobj)
            for index, row in pending:
                points = sample["data"][index]
                labels = sample["label"][index].astype(bool)
                context, thin = read_tooth(points, labels, row, volume)
                save_features(args.output / f"{index}.npz", index, points, context, thin, args.hks_channels)


if __name__ == "__main__":
    main()
