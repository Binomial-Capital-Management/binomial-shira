from __future__ import annotations

from typing import Any

import numpy as np


def changed_rows(X: np.ndarray, X_prev: np.ndarray) -> np.ndarray:
    assert X.shape == X_prev.shape and X.ndim == 2
    same = (X == X_prev) | (np.isnan(X) & np.isnan(X_prev)) if X.dtype.kind == "f" else X == X_prev
    return np.flatnonzero(~same.all(axis=1))


def predict(model: Any, X: Any, X_prev: Any, out_prev: Any, method: str = "predict", full_above: float = 0.5) -> Any:
    assert 0.0 <= full_above <= 1.0
    fn = getattr(model, method)
    X, X_prev = np.asarray(X), np.asarray(X_prev)
    prev = np.asarray(out_prev)
    if X.shape != X_prev.shape or X.dtype != X_prev.dtype or X.ndim != 2 or prev.shape[:1] != X.shape[:1]:
        return fn(X)
    idx = changed_rows(X, X_prev)
    if idx.size > full_above * X.shape[0]:
        return fn(X)
    out = prev.copy()
    if idx.size:
        out[idx] = fn(np.ascontiguousarray(X[idx]))
    return out
