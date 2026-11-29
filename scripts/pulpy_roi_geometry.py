"""Geometry and intensity operations from the study's Pulpy3D ROI exporter."""

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    binary_opening,
    generate_binary_structure,
    label,
)


def get_bbox(mask, margin=8):
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        raise ValueError("mask is empty")
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    mins = np.maximum(mins - margin, 0)
    maxs = np.minimum(maxs + margin, mask.shape)
    return mins, maxs


def crop_roi(arr, mins, maxs):
    return arr[
        mins[0]:maxs[0],
        mins[1]:maxs[1],
        mins[2]:maxs[2]
    ]


def normalize_intensity(image, tooth_mask):
    vals = image[tooth_mask > 0]
    if len(vals) == 0:
        raise ValueError("no valid tooth voxels for intensity normalization")

    p1, p99 = np.percentile(vals, [1, 99])
    image_clip = np.clip(image, p1, p99)

    vals2 = image_clip[tooth_mask > 0]
    mu = vals2.mean()
    sigma = vals2.std() + 1e-8

    image_norm = (image_clip - mu) / sigma
    stat = {
        "clip_p1": float(p1),
        "clip_p99": float(p99),
        "mu": float(mu),
        "sigma": float(sigma),
    }
    return image_norm, stat


def volume_to_points(image_norm, tooth_mask, pulp_mask, spacing):
    idx = np.argwhere(tooth_mask > 0).astype(np.int32)

    xyz = idx.astype(np.float32)
    xyz[:, 0] *= spacing[0]
    xyz[:, 1] *= spacing[1]
    xyz[:, 2] *= spacing[2]

    intensity = image_norm[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float32)
    labels = (pulp_mask[idx[:, 0], idx[:, 1], idx[:, 2]] > 0).astype(np.int64)

    points = np.concatenate([xyz, intensity[:, None]], axis=1)
    return points, labels, idx


def normalize_xyz(points):
    xyz = points[:, :3].copy()
    center = xyz.mean(axis=0, keepdims=True)
    xyz_centered = xyz - center
    scale = np.max(np.linalg.norm(xyz_centered, axis=1)) + 1e-8
    xyz_norm = xyz_centered / scale

    points_norm = points.copy()
    points_norm[:, :3] = xyz_norm
    return points_norm, center.reshape(-1), float(scale)


def keep_largest_connected_component(mask):
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return mask.astype(np.uint8)

    structure = generate_binary_structure(3, 2)
    cc, n_cc = label(mask, structure=structure)
    if n_cc == 0:
        return mask.astype(np.uint8)

    best_id = None
    best_size = -1
    for i in range(1, n_cc + 1):
        size = int((cc == i).sum())
        if size > best_size:
            best_size = size
            best_id = i

    largest = (cc == best_id)
    return largest.astype(np.uint8)


def get_pulp_components(pulp_mask, min_size=20):
    """返回所有足够大的 pulp 连通块。"""
    structure = generate_binary_structure(3, 2)
    cc, n_cc = label(pulp_mask.astype(bool), structure=structure)
    components = []
    for i in range(1, n_cc + 1):
        comp = (cc == i)
        size = int(comp.sum())
        if size >= min_size:
            components.append((i, comp.astype(np.uint8), size))
    # 按体素数从大到小排序，便于稳定命名和调试
    components = sorted(components, key=lambda x: x[2], reverse=True)
    return components


def crop_to_pulp_local_region(tooth_mask, pulp_mask, margin=15):
    coords = np.argwhere(pulp_mask > 0)
    if len(coords) == 0:
        return tooth_mask

    mins = coords.min(axis=0) - margin
    maxs = coords.max(axis=0) + margin

    mins = np.maximum(mins, 0)
    maxs = np.minimum(maxs, tooth_mask.shape)

    local_mask = np.zeros_like(tooth_mask)
    local_mask[
        mins[0]:maxs[0],
        mins[1]:maxs[1],
        mins[2]:maxs[2]
    ] = 1

    return (tooth_mask.astype(np.uint8) * local_mask.astype(np.uint8)).astype(np.uint8)


def build_complete_tooth_from_image(image, pulp_mask,
                                    seed_dilate_iters=20,
                                    intensity_percentile=78,
                                    closing_iters=2,
                                    opening_iters=1,
                                    min_component_size=1500,
                                    local_crop_margin=15,
                                    tooth_mask_hint=None):
    """单颗牙样本的 tooth-centered region 构造。"""
    pulp = (pulp_mask > 0)
    if pulp.sum() == 0:
        raise ValueError("pulp mask is empty")

    if tooth_mask_hint is not None and int((tooth_mask_hint > 0).sum()) > 0:
        tooth = keep_largest_connected_component((tooth_mask_hint > 0) | pulp)
        tooth = crop_to_pulp_local_region(tooth, pulp, margin=local_crop_margin)
        tooth = keep_largest_connected_component(tooth | pulp)
        return tooth.astype(np.uint8), {
            "strategy": "provided_tooth_mask_lcc_local",
            "threshold": None,
            "n_components": 1,
            "provided_tooth_voxels": int((tooth_mask_hint > 0).sum()),
        }

    search_region = binary_dilation(pulp, iterations=seed_dilate_iters)
    vals = image[search_region]
    if len(vals) == 0:
        raise ValueError("search region is empty")

    thr = np.percentile(vals, intensity_percentile)
    tooth_candidate = (image >= thr) & search_region

    tooth_candidate = binary_closing(tooth_candidate, iterations=closing_iters)
    if opening_iters > 0:
        tooth_candidate = binary_opening(tooth_candidate, iterations=opening_iters)
    tooth_candidate = binary_fill_holes(tooth_candidate)

    structure = generate_binary_structure(3, 2)
    cc, n_cc = label(tooth_candidate, structure=structure)

    if n_cc == 0:
        tooth = keep_largest_connected_component(search_region | pulp)
        tooth = crop_to_pulp_local_region(tooth, pulp, margin=local_crop_margin)
        return tooth.astype(np.uint8), {
            "strategy": "fallback_search_region_lcc_local",
            "threshold": float(thr),
            "n_components": 0,
        }

    pulp_labels = cc[pulp]
    pulp_labels = pulp_labels[pulp_labels > 0]

    if len(pulp_labels) == 0:
        tooth = keep_largest_connected_component(search_region | pulp)
        tooth = crop_to_pulp_local_region(tooth, pulp, margin=local_crop_margin)
        return tooth.astype(np.uint8), {
            "strategy": "fallback_no_pulp_connected_component_lcc_local",
            "threshold": float(thr),
            "n_components": int(n_cc),
        }

    ids, counts = np.unique(pulp_labels, return_counts=True)
    best_id = ids[np.argmax(counts)]
    tooth = (cc == best_id)

    if tooth.sum() < min_component_size:
        tooth = keep_largest_connected_component(search_region | pulp)
        tooth = crop_to_pulp_local_region(tooth, pulp, margin=local_crop_margin)
        return tooth.astype(np.uint8), {
            "strategy": "fallback_small_component_lcc_local",
            "threshold": float(thr),
            "n_components": int(n_cc),
            "best_component_size": int(tooth.sum()),
        }

    tooth = keep_largest_connected_component(tooth | pulp)
    tooth = crop_to_pulp_local_region(tooth, pulp, margin=local_crop_margin)
    tooth = keep_largest_connected_component(tooth | pulp)

    return tooth.astype(np.uint8), {
        "strategy": "connected_component_from_intensity_candidate_lcc_local",
        "threshold": float(thr),
        "n_components": int(n_cc),
        "best_component_size": int(tooth.sum()),
    }
