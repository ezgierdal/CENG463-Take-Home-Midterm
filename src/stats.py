"""Resampling statistics shared by Q2 and Q5 (binary Macro-F1, bootstrap intervals)."""
from __future__ import annotations

import numpy as np

from .config import SEED


def macro_f1_rows(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """Binary Macro-F1 for every row of 2-D arrays of labels / predictions (vectorised)."""
    tp = ((y == 1) & (yhat == 1)).sum(1); fp = ((y == 0) & (yhat == 1)).sum(1)
    fn = ((y == 1) & (yhat == 0)).sum(1); tn = ((y == 0) & (yhat == 0)).sum(1)
    f1_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    f1_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / np.maximum(2 * tn + fn + fp, 1), 0.0)
    return (f1_pos + f1_neg) / 2


def _resample_index(n: int, b: int, seed: int, chunk: int = 500):
    rng = np.random.default_rng(seed)
    for start in range(0, b, chunk):
        yield rng.integers(0, n, size=(min(chunk, b - start), n))


def bootstrap_macro_f1(y, yhat, b: int = 2000, seed: int = SEED) -> np.ndarray:
    """Bootstrap distribution of Macro-F1 (sampling unit: one row, resampled with replacement)."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    return np.concatenate([macro_f1_rows(y[i], yhat[i]) for i in _resample_index(len(y), b, seed)])


def paired_bootstrap_diff(y, yhat_a, yhat_b, b: int = 5000, seed: int = SEED) -> np.ndarray:
    """Bootstrap distribution of Macro-F1(A) - Macro-F1(B); the SAME resampled rows are used for both models."""
    y, a, c = np.asarray(y), np.asarray(yhat_a), np.asarray(yhat_b)
    return np.concatenate([macro_f1_rows(y[i], a[i]) - macro_f1_rows(y[i], c[i])
                           for i in _resample_index(len(y), b, seed)])
