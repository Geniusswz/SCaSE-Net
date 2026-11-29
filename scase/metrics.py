"""Evaluation of binary labels on the common point set."""

import numpy as np
from scipy.spatial import cKDTree


def distances(points,prediction,truth):
    p,q=points[prediction],points[truth]
    if not (len(p) and len(q)):
        return None,None,None,None
    p_to_q=cKDTree(q).query(p,k=1)[0]
    q_to_p=cKDTree(p).query(q,k=1)[0]
    hd95=float(max(np.percentile(p_to_q,95),np.percentile(q_to_p,95)))
    d1,d2=float(p_to_q.mean()),float(q_to_p.mean())
    return hd95,(d1+d2)/2,d1,d2


def empirical_ap(probability, truth):
    order = np.argsort(-probability, kind="stable")
    sorted_scores = probability[order]
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    true_pos = np.cumsum(truth[order])[ends]
    return float(np.sum(np.diff(true_pos, prepend=0) * true_pos / (ends + 1)) / truth.sum())


def mean_defined(values):
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def metrics(probability, truth, threshold, coordinates, scales, membership):
    pred = probability >= threshold
    tp = (pred & truth).sum(1)
    size_pred, size_ref = pred.sum(1), truth.sum(1)
    d = np.array([
        [np.nan if value is None else value for value in distances(x, p, y)[:2]]
        for x, p, y in zip(coordinates, pred, truth)
    ])
    roi = dict(
        dice=2 * tp / (size_pred + size_ref),
        iou=tp / (size_pred + size_ref - tp),
        precision=tp / np.maximum(size_pred, 1),
        recall=tp / size_ref,
        hd95=d[:, 0],
        assd=d[:, 1],
        assd_mm=d[:, 1] * scales,
        ap=np.array([empirical_ap(p, y) for p, y in zip(probability, truth)]),
    )
    summary = {key: mean_defined(values) for key, values in roi.items()}
    summary.update(
        threshold=threshold,
        case_dice=float(np.mean((membership @ roi["dice"]) / membership.sum(1))),
        distance_valid=int(np.isfinite(roi["assd"]).sum()),
        empty_predictions=int((size_pred == 0).sum()),
    )
    return summary, roi


def paired(difference, membership, bootstrap):
    valid = np.isfinite(difference)
    masked = np.where(valid, difference, 0)
    counts = bootstrap @ membership @ valid
    estimates = (bootstrap @ membership @ masked)[counts > 0] / counts[counts > 0]
    return dict(diff=float(masked.sum() / valid.sum()),
                ci95=np.quantile(estimates, [.025, .975]).tolist(),
                n=int(valid.sum()))


def evaluate(probability, truth, threshold, coordinates, thin, groups, scales):
    """Report tooth-macro scores, retaining the same order for paired comparisons."""
    membership = (np.unique(groups)[:, None] == groups).astype(np.int64)
    summary, per_tooth = metrics(probability, truth, threshold, coordinates, scales, membership)
    predicted = probability >= threshold
    thin_count = thin.sum(axis=1)
    per_tooth["thin_recall"] = np.divide(
        (predicted & thin).sum(axis=1),
        thin_count,
        out=np.full(len(truth), np.nan),
        where=thin_count > 0,
    )
    per_tooth["fp_per_tooth"] = (predicted & ~truth).sum(axis=1)
    per_tooth["hd95_header"] = per_tooth["hd95"] * scales
    for field in ("thin_recall", "fp_per_tooth", "hd95_header"):
        summary[field] = mean_defined(per_tooth[field])
    summary["thin_positive_teeth"] = int((thin_count > 0).sum())
    return summary, per_tooth
