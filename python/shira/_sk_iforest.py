from __future__ import annotations

import ctypes
import numbers
import os
import warnings
from typing import Any

import numpy as np

from . import _lib as _shlib

_P = ctypes.c_void_p
_I64 = ctypes.c_int64
_FN: dict[str, Any] = {}
last_line: list[str] = []


def _fn(dtype: Any) -> Any:
    name = "shira_iforest_fit_f64" if dtype == np.float64 else "shira_iforest_fit_f32"
    if name not in _FN:
        f = getattr(_shlib.lib(), name)
        f.restype = ctypes.c_int
        f.argtypes = [_P, _I64, _I64, _I64, _I64, ctypes.c_int32, ctypes.c_uint64, _I64,
                      _P, _P, _P, _P, _P, _P, _P, _P]
        _FN[name] = f
    return _FN[name]


def mode_on() -> bool:
    return os.environ.get("SHIRA_FOREST_MODE", "") != "ordinary"


def why_not(est: Any, args: tuple, kwargs: dict) -> str | None:
    from scipy.sparse import issparse

    if not mode_on():
        return "SHIRA_FOREST_MODE=ordinary (stock's draws and bits)"
    X = args[0] if args else kwargs.get("X")
    sw = args[2] if len(args) > 2 else kwargs.get("sample_weight")
    if X is None or issparse(X):
        return "sparse or missing X"
    if sw is not None:
        return "sample_weight"
    if est.bootstrap or getattr(est, "warm_start", False):
        return "bootstrap or warm_start"
    if not (isinstance(est.max_features, numbers.Real) and float(est.max_features) == 1.0):
        return f"max_features {est.max_features!r}"
    return None


def _max_samples(est: Any, n: int) -> int:
    ms = est.max_samples
    if isinstance(ms, str) and ms == "auto":
        return min(256, n)
    if isinstance(ms, numbers.Integral):
        if ms > n:
            warnings.warn("max_samples (%s) is greater than the total number of samples (%s). max_samples will be set "
                          "to n_samples for estimation." % (ms, n))
            return n
        return int(ms)
    return int(ms * n)


def _grow(X: np.ndarray, n_trees: int, m: int, depth: int, seed: int) -> tuple:
    n, p = X.shape
    cap = 2 * m - 1
    feat = np.empty(n_trees * cap, dtype=np.int32)
    thr = np.empty(n_trees * cap, dtype=np.float64)
    left = np.empty(n_trees * cap, dtype=np.int64)
    right = np.empty(n_trees * cap, dtype=np.int64)
    nns = np.empty(n_trees * cap, dtype=np.int64)
    dep = np.empty(n_trees * cap, dtype=np.int32)
    count = np.zeros(n_trees, dtype=np.int64)
    samples = np.empty(n_trees * m, dtype=np.int64)
    rc = _fn(X.dtype)(X.ctypes.data, n, p, n_trees, m, depth, seed, cap, feat.ctypes.data, thr.ctypes.data,
                      left.ctypes.data, right.ctypes.data, nns.ctypes.data, dep.ctypes.data, count.ctypes.data,
                      samples.ctypes.data)
    if rc == 3:
        raise ValueError("a drawn row holds NaN or inf (the older route handles missing values as stock does)")
    assert rc == 0, f"shira_iforest_fit: rc {rc}"
    return cap, feat, thr, left, right, nns, dep, count, samples.reshape(n_trees, m)


def _trees(est: Any, p: int, depth: int, seeds: np.ndarray, grown: tuple) -> tuple:
    from sklearn.base import clone
    from sklearn.ensemble._iforest import _average_path_length
    from sklearn.tree._tree import Tree

    from ._sk_dropin_trees import _NODE_DTYPE

    cap, feat, thr, left, right, nns, dep, count, _ = grown
    template = clone(est.estimator_)
    out, apl, dpl = [], [], []
    one = np.array([1], dtype=np.intp)
    for t in range(len(count)):
        c = int(count[t])
        s = slice(t * cap, t * cap + c)
        nodes = np.zeros(c, dtype=_NODE_DTYPE)
        nodes["left_child"], nodes["right_child"] = left[s], right[s]
        nodes["feature"], nodes["threshold"] = feat[s], thr[s]
        nodes["n_node_samples"] = nns[s]
        nodes["weighted_n_node_samples"] = nns[s]
        tree = Tree(p, one, 1)
        tree.__setstate__({"max_depth": int(dep[s].max()), "node_count": c, "nodes": nodes,
                           "values": np.zeros((c, 1, 1), dtype=np.float64)})
        e = object.__new__(type(template))
        e.__dict__.update(template.__dict__)
        e.random_state = int(seeds[t])
        e.n_features_in_, e.n_outputs_, e.max_features_, e.tree_ = p, 1, 1, tree
        out.append(e)
        apl.append(_average_path_length(nns[s]))
        dpl.append(dep[s].astype(np.int64) + 1)
    assert len(out) == len(count)
    return out, tuple(apl), tuple(dpl)


def fit(est: Any, args: tuple, kwargs: dict) -> None:
    from sklearn.utils import check_random_state
    from sklearn.utils.validation import validate_data

    X = validate_data(est, args[0] if args else kwargs.get("X"), dtype=[np.float64, np.float32],
                      ensure_all_finite=False, order="C")
    n, p = X.shape
    m = _max_samples(est, n)
    assert 1 <= m <= n, (m, n)
    depth = int(np.ceil(np.log2(max(m, 2))))
    rnd = check_random_state(est.random_state)
    seeds = rnd.randint(np.iinfo(np.int32).max, size=int(est.n_estimators))
    est.max_samples_ = m
    est._n_samples, est._max_samples, est._max_features, est._sample_weight = n, m, p, None
    est.estimator_ = clone_estimator(est, depth)
    grown = _grow(X, int(est.n_estimators), m, depth, int(seeds[0]) * 2654435761 + int(seeds[-1]))
    est.estimators_, est._average_path_length_per_tree, est._decision_path_lengths = _trees(est, p, depth, seeds, grown)
    est.estimators_features_ = [np.arange(p) for _ in range(len(est.estimators_))]
    est._seeds = seeds
    est._shira_if_samples = grown[8]
    if est.contamination == "auto":
        est.offset_ = -0.5
    else:
        est.offset_ = np.percentile(est._score_samples(X), 100.0 * est.contamination)
    last_line.append(f"IsolationForest: {len(est.estimators_)} trees of {m} rows in one call (own draws; "
                     f"SHIRA_FOREST_MODE=ordinary = stock's draws)")


def clone_estimator(est: Any, depth: int) -> Any:
    from sklearn.base import clone

    e = clone(est._get_estimator())
    e.max_depth = depth
    return e
