"""Point selection and CBCT / graph descriptors used in the paper."""

import itertools
from typing import Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

POINT_COUNT = 8192
OFFSETS = np.delete(np.stack(np.unravel_index(np.arange(27), (3, 3, 3)), axis=1) - 1, 13, axis=0)
QUANTILES = (0, 4, 8, 12, 17, 21, 25)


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


def descriptors(gray,coords):
    idx=tuple(coords.T)
    center=gray[idx]
    patch_idx=tuple(np.moveaxis(coords[:,None]+OFFSETS[None]+1,-1,0))
    patch=np.pad(gray,1,mode='edge')[patch_idx]-center[:,None]
    channels=[(gaussian_filter(gray,s)-gray)[idx] for s in (.8,1.6,2.8)]
    # Taking only the requested Hessians leaves the voxel filters unchanged.
    for scale in (.8,1.6):
        hess=np.empty((len(coords),3,3),dtype=np.float32)
        for a,b in itertools.combinations_with_replacement(range(3),2):
            order=np.bincount([a,b],minlength=3)
            value=(gaussian_filter(gray,scale,order=order)*scale**2)[idx]
            hess[:,a,b]=hess[:,b,a]=value
        eig=np.linalg.eigvalsh(hess)
        u,v,w=np.take_along_axis(eig,np.argsort(np.abs(eig),axis=-1),axis=-1).T
        denom=np.sqrt(np.maximum(v*w,0))+1e-5
        tube=np.maximum(v,0)*(w>0)*np.exp(-.5*(u/denom).clip(-10,10)**2)
        channels.extend((u,v,w,tube))
    return np.column_stack((center,np.sort(patch,axis=1)[:,QUANTILES],*channels)).astype(np.float32)


def coordinate_encoding(xyz):
    """Eight fixed Fourier channels, computed on the original ROI sample."""
    directions = np.array(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)),
                          dtype=np.float32) / np.sqrt(3)
    phase = np.pi * (xyz @ directions.T)
    encoded = np.concatenate((np.sin(phase), np.cos(phase)), axis=1)
    scale = encoded.std(axis=0, keepdims=True)
    return ((encoded - encoded.mean(axis=0, keepdims=True))
            / np.where(scale < 1e-8, 1., scale)).astype(np.float32)


def build_knn_graph(
    xyz: np.ndarray,
    k: int = 16,
    sigma: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build symmetric KNN graph with Gaussian kernel weights.

    Args:
        xyz: (N, 3) normalized point cloud coordinates
        k: Number of nearest neighbors
        sigma: Gaussian kernel bandwidth. If None, auto-compute as median edge length

    Returns:
        adjacency: (N, N) symmetric adjacency matrix (sparse)
        edges: (N, k) KNN indices
    """
    N = xyz.shape[0]

    # Build KNN tree
    tree = cKDTree(xyz)

    # Query k+1 neighbors (including self)
    distances, indices = tree.query(xyz, k=k+1)

    # Remove self (first column)
    distances = distances[:, 1:]  # (N, k)
    edges = indices[:, 1:]        # (N, k)

    # Auto-compute sigma if not provided
    if sigma is None:
        sigma = np.median(distances)
        if sigma < 1e-8:
            sigma = 0.1  # Fallback for degenerate cases

    # Compute Gaussian weights
    weights = np.exp(-distances**2 / (sigma**2))  # (N, k)

    # Build sparse adjacency matrix
    row_indices = np.repeat(np.arange(N), k)
    col_indices = edges.flatten()
    values = weights.flatten()

    # Create sparse matrix
    adjacency = csr_matrix((values, (row_indices, col_indices)), shape=(N, N))

    # Symmetrize: A = (A + A^T) / 2
    adjacency = (adjacency + adjacency.T) / 2

    return adjacency, edges


def compute_hks(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    n_scales: int = 8
) -> np.ndarray:
    """
    Compute Heat Kernel Signature (HKS) at multiple time scales.

    HKS(i, t) = Σ_k exp(-λ_k * t) * φ_k(i)^2

    Args:
        eigenvalues: (n_eig,) eigenvalues
        eigenvectors: (N, n_eig) eigenvectors
        n_scales: Number of time scales

    Returns:
        hks: (N, n_scales) HKS features
    """
    N, n_eig = eigenvectors.shape

    # Compute time scales in log-space
    lambda_min = eigenvalues[0]
    lambda_max = eigenvalues[-1]

    # Avoid log(0)
    if lambda_min < 1e-8:
        lambda_min = 1e-8
    if lambda_max < 1e-8:
        lambda_max = 1.0

    # Log-space uniform sampling
    log_t_min = -np.log(lambda_max)
    log_t_max = -np.log(lambda_min)
    log_t = np.linspace(log_t_min, log_t_max, n_scales)
    time_scales = np.exp(log_t)  # (n_scales,)

    # Compute HKS
    hks = np.zeros((N, n_scales))

    for i, t in enumerate(time_scales):
        # exp(-λ_k * t) for all k
        decay = np.exp(-eigenvalues * t)  # (n_eig,)

        # HKS(i, t) = Σ_k exp(-λ_k * t) * φ_k(i)^2
        hks[:, i] = (eigenvectors**2 @ decay)  # (N,)

    return hks


def normalize_hks(hks: np.ndarray) -> np.ndarray:
    """
    Normalize HKS features (zero mean, unit variance per channel).

    Args:
        hks: (N, n_scales) HKS features

    Returns:
        hks_normalized: (N, n_scales) normalized HKS
    """
    mean = hks.mean(axis=0, keepdims=True)  # (1, n_scales)
    std = hks.std(axis=0, keepdims=True)    # (1, n_scales)

    # Avoid division by zero
    std[std < 1e-8] = 1.0

    hks_normalized = (hks - mean) / std

    return hks_normalized


def hks_encoding(xyz, sample_index, channels=8, graph_k=16):
    """Compute the normalized HKS channels in the published fold-0 experiment."""
    adjacency, _ = build_knn_graph(xyz, k=graph_k)
    degree = np.asarray(adjacency.sum(1)).ravel().clip(min=1.e-12)
    inverse = sparse.diags(degree**-.5)
    laplacian = sparse.eye(len(xyz), format="csr") - inverse @ adjacency @ inverse
    rng = np.random.default_rng(42 + sample_index)
    values, vectors = eigsh(laplacian, k=33, which="SM", v0=rng.normal(size=len(xyz)))
    order = np.argsort(values)[1:]
    return normalize_hks(compute_hks(values[order], vectors[:, order], channels)).astype(np.float32)


def thin_points(xyz, truth, crop_shape):
    """Mark the sampled reference points that satisfy the thin-structure criterion."""
    mask = np.zeros(crop_shape, dtype=bool)
    mask[tuple(xyz[truth].T)] = True
    return (mask & (maximum_filter(distance_transform_edt(mask), size=5) <= 1.5))[tuple(xyz.T)]
