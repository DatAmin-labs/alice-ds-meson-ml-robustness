"""Controlled feature perturbation used by robustness experiments."""

import numpy as np


def gaussian_smear(values: np.ndarray, sigma: float, *, scales: np.ndarray | None = None, seed: int = 42) -> np.ndarray:
    """Add N(0, sigma^2 * feature_scale^2) noise without mutating the input."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError("values must be a two-dimensional feature matrix")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    feature_scales = np.asarray(scales if scales is not None else array.std(axis=0))
    if feature_scales.shape != (array.shape[1],):
        raise ValueError("scales must contain one value per feature")
    feature_scales = np.where(feature_scales == 0, 1.0, feature_scales)
    noise = np.random.default_rng(seed).normal(0.0, sigma * feature_scales, size=array.shape)
    return array + noise
