from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np

LOG = logging.getLogger("shira.sklearn")
NAME = "AdaBoostRegressor"
CLF = "AdaBoostClassifier"
SMALL = 2_500
CAP = 50_000
log: list[dict] = []


def sample_rows(n: int) -> int:
    assert n >= 1
    m = n if n <= SMALL else min(n, max(SMALL, min(n // 4, CAP)))
    assert 1 <= m <= n
    return m


def exact_mode() -> bool:
    return os.environ.get("SHIRA_FOREST_MODE", "") == "ordinary"


ROUND_ENV = "SHIRA_ADA_ROUND"


def round_kind() -> str:
    k = os.environ.get(ROUND_ENV, "all")
    if k not in ("all", "sample"):
        raise ValueError(f"{ROUND_ENV} must be 'all' or 'sample', got {k!r}")
    return k


def why_not(est: Any, args: tuple, kwargs: dict) -> str | None:
    if not (2 <= len(args) <= 3) or not set(kwargs) <= {"sample_weight"} or (len(args) == 3 and kwargs):
        return "fit arguments outside fit(X, y[, sample_weight])"
    X = args[0]
    if hasattr(X, "tocsr") or hasattr(X, "tocsc"):
        return "sparse X"
    if type(est).__name__ != CLF and est.loss not in ("linear", "square", "exponential"):
        return f"loss {est.loss!r}"
    return None


def _exact_tree(est: Any, x32: np.ndarray, y: np.ndarray, idx: np.ndarray, base: Any) -> np.ndarray:
    from . import _sk_dropin_trees as trees

    xc = np.ascontiguousarray(x32[idx])
    with trees.round_lists(base, idx, xc):
        est.fit(xc, y[idx])
    return est.predict(x32)


def _all_tree(est: Any, x32: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    cnt = np.bincount(idx, minlength=x32.shape[0]).astype(np.float64)
    assert cnt.shape == (x32.shape[0],) and float(cnt.sum()) == float(idx.size)
    est.fit(x32, y, sample_weight=cnt)
    return est.predict(x32)


def _round_tree(est: Any, x32: np.ndarray, y: np.ndarray, idx: np.ndarray, m: int, th: int, base: Any) -> np.ndarray:
    from shira_cpp import node_stats_cpp

    from . import _sk_dropin_trees as trees

    n = x32.shape[0]
    cnt = np.bincount(idx, minlength=n).astype(np.float64)
    s = np.ascontiguousarray(idx[:m])
    xs = np.ascontiguousarray(x32[s])
    with trees.round_lists(base, s, xs):
        est.fit(xs, y[s])
    t = est.tree_
    assert t.n_outputs == 1 and t.node_count >= 1
    ow, owy, owy2 = node_stats_cpp.node_stats([t], x32, y, cnt, th)
    ow, owy, owy2 = ow[0], owy[0], owy2[0]
    has = ow > 0.0
    assert bool(has[0]), "the root holds no drawn row"
    mean = owy[has] / ow[has]
    t.value[has, 0, 0] = mean
    t.impurity[has] = np.maximum(owy2[has] / ow[has] - mean * mean, 0.0)
    t.n_node_samples[:] = ow.astype(np.int64)
    t.weighted_n_node_samples[:] = ow
    ids, _ = node_stats_cpp.leaf_ids([t], x32, th)
    leaf = t.children_left == -1
    return np.asarray(t.value[leaf, 0, 0], dtype=np.float64)[ids[0]]


def _boost(self: Any, iboost: int, x32: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, random_state: Any,
           m: int, th: int, base: Any) -> tuple:
    assert 0 <= iboost < self.n_estimators and -1 <= m <= x32.shape[0]
    estimator = self._make_estimator(random_state=random_state)
    n = x32.shape[0]
    bootstrap_idx = random_state.choice(np.arange(n), size=n, replace=True, p=sample_weight)
    if m == 0:
        y_predict = _exact_tree(estimator, x32, y, bootstrap_idx, base)
    elif m == -1:
        y_predict = _all_tree(estimator, x32, y, bootstrap_idx)
    else:
        y_predict = _round_tree(estimator, x32, y, bootstrap_idx, m, th, base)
    error_vect = np.abs(y_predict - y)
    sample_mask = sample_weight > 0
    masked_sample_weight = sample_weight[sample_mask]
    masked_error_vector = error_vect[sample_mask]
    error_max = masked_error_vector.max()
    if error_max != 0:
        masked_error_vector /= error_max
    if self.loss == "square":
        masked_error_vector **= 2
    elif self.loss == "exponential":
        masked_error_vector = 1.0 - np.exp(-masked_error_vector)
    estimator_error = (masked_sample_weight * masked_error_vector).sum()
    if estimator_error <= 0:
        return sample_weight, 1.0, 0.0
    elif estimator_error >= 0.5:
        if len(self.estimators_) > 1:
            self.estimators_.pop(-1)
        return None, None, None
    beta = estimator_error / (1.0 - estimator_error)
    estimator_weight = self.learning_rate * np.log(1.0 / beta)
    if not iboost == self.n_estimators - 1:
        sample_weight[sample_mask] *= np.power(beta, (1.0 - masked_error_vector) * self.learning_rate)
    return sample_weight, estimator_weight, estimator_error


def _round_stump(est: Any, x32: np.ndarray, y: np.ndarray, sw: np.ndarray, m: int, th: int) -> np.ndarray:
    from shira_cpp import node_stats_cpp

    from . import _sk_first_read as fr

    n = x32.shape[0]
    rows = fr.class_rows(y, fr.stride(n, m)) if m < n else np.arange(n)
    est.fit(x32[rows], y[rows], sample_weight=sw[rows])
    fr.resolve_classes(est, x32, fr.encode_classes(est, y), th, sw)
    t = est.tree_
    ids, _ = node_stats_cpp.leaf_ids([t], x32, th)
    frac = np.asarray(t.value[t.children_left == -1, 0, :], dtype=np.float64)
    return np.asarray(est.classes_).take(np.argmax(frac[ids[0]], axis=1), axis=0)


def _boost_clf(self: Any, iboost: int, x32: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, random_state: Any,
               m: int, th: int) -> tuple:
    assert 0 <= iboost < self.n_estimators and 1 <= m <= x32.shape[0]
    estimator = self._make_estimator(random_state=random_state)
    y_predict = _round_stump(estimator, x32, y, sample_weight, m, th)
    if iboost == 0:
        self.classes_ = getattr(estimator, "classes_", None)
        self.n_classes_ = len(self.classes_)
    incorrect = y_predict != y
    estimator_error = np.mean(np.average(incorrect, weights=sample_weight, axis=0))
    if estimator_error <= 0:
        return sample_weight, 1.0, 0.0
    n_classes = self.n_classes_
    if estimator_error >= 1.0 - (1.0 / n_classes):
        self.estimators_.pop(-1)
        if len(self.estimators_) == 0:
            raise ValueError("BaseClassifier in AdaBoostClassifier ensemble is worse than random, ensemble can not be fit.")
        return None, None, None
    estimator_weight = self.learning_rate * (np.log((1.0 - estimator_error) / estimator_error) + np.log(n_classes - 1.0))
    if not iboost == self.n_estimators - 1:
        sample_weight = np.exp(np.log(sample_weight) + estimator_weight * incorrect * (sample_weight > 0))
    return sample_weight, estimator_weight, estimator_error


def prepare(self: Any, X: Any, y: Any, sample_weight: Any) -> tuple:
    import sklearn.ensemble._weight_boosting as wb
    from sklearn.base import is_regressor

    wb._raise_for_unsupported_routing(self, "fit", sample_weight=sample_weight)
    X, y = wb.validate_data(self, X, y, accept_sparse=["csr", "csc"], ensure_2d=True, allow_nd=True, dtype=None,
                            y_numeric=is_regressor(self))
    sample_weight = wb._check_sample_weight(sample_weight, X, dtype=np.float64, copy=True, ensure_non_negative=True)
    sample_weight /= sample_weight.sum()
    assert X.shape[0] == sample_weight.shape[0]
    return X, y, sample_weight


def fit(self: Any, X: Any, y: Any, sample_weight: np.ndarray, th: int, exact: bool = False) -> Any:
    import ctypes

    from shira_cpp import sk_exact_cpp as sx

    x32 = np.ascontiguousarray(X, dtype=np.float32)
    kind = "exact" if exact else round_kind()
    base = ctypes.c_void_p()
    if kind != "all":
        rc = sx._lib_x().shira_skx_pre_new(ctypes.byref(base), x32.ctypes.data, x32.shape[0], x32.shape[1], th)
        if rc != 0:
            raise RuntimeError(f"shira_skx_pre_new returned {rc}")
    try:
        return _fit_rounds(self, x32, y, sample_weight, th, base, kind)
    finally:
        if base.value:
            sx._lib_x().shira_skx_pre_free(base)


def _fit_rounds(self: Any, x32: np.ndarray, y: Any, sample_weight: np.ndarray, th: int, base: Any,
                kind: str) -> Any:
    import warnings

    import sklearn.ensemble._weight_boosting as wb

    t0 = time.perf_counter()
    self._validate_estimator()
    self.estimators_ = []
    self.estimator_weights_ = np.zeros(self.n_estimators, dtype=np.float64)
    self.estimator_errors_ = np.ones(self.n_estimators, dtype=np.float64)
    random_state = wb.check_random_state(self.random_state)
    epsilon = np.finfo(sample_weight.dtype).eps
    clf = type(self).__name__ == CLF
    yv = np.asarray(y) if clf else np.ascontiguousarray(y, dtype=np.float64)
    assert x32.ndim == 2 and yv.shape == (x32.shape[0],) and kind in ("exact", "all", "sample")
    assert not clf or kind == "sample", "the classifier's default and exact rounds are stock's own fit (sklearn.py)"
    m = {"exact": 0, "all": -1}.get(kind) if kind != "sample" else sample_rows(x32.shape[0])
    zero_weight_mask = sample_weight == 0.0
    for iboost in range(self.n_estimators):
        sample_weight = np.clip(sample_weight, a_min=epsilon, a_max=None)
        sample_weight[zero_weight_mask] = 0.0
        if clf:
            sample_weight, estimator_weight, estimator_error = _boost_clf(self, iboost, x32, yv, sample_weight,
                                                                          random_state, m, th)
        else:
            sample_weight, estimator_weight, estimator_error = _boost(self, iboost, x32, yv, sample_weight,
                                                                      random_state, m, th, base)
        if sample_weight is None:
            break
        self.estimator_weights_[iboost] = estimator_weight
        self.estimator_errors_[iboost] = estimator_error
        if estimator_error == 0:
            break
        sample_weight_sum = np.sum(sample_weight)
        if not np.isfinite(sample_weight_sum):
            warnings.warn(("Sample weights have reached infinite values,"
                           f" at iteration {iboost}, causing overflow. "
                           "Iterations stopped. Try lowering the learning rate."), stacklevel=2)
            break
        if sample_weight_sum <= 0:
            break
        if iboost < self.n_estimators - 1:
            sample_weight /= sample_weight_sum
    secs = time.perf_counter() - t0
    line = {"exact": f"fitted the exact chain (SHIRA_FOREST_MODE=ordinary): {len(self.estimators_)} trees, stock's "
                     f"trees bit for bit, lists from one presort of X ({secs:.2f} s)",
            "all": f"fitted on SHIRA (default): {len(self.estimators_)} trees, each round's tree on all rows with "
                   f"the round's draw as weights, tie mode ties, one presort of X ({secs:.2f} s); "
                   f"SHIRA_FOREST_MODE=ordinary = the exact chain",
            "sample": f"fitted on a sample inside each round (SHIRA_ADA_ROUND=sample): {len(self.estimators_)} trees, "
                      f"each SHAPE on {m} of {x32.shape[0]} rows, every node's statistics from all rows ({secs:.2f} s)"}[kind]
    name = type(self).__name__
    log.append({"name": name, "n": int(x32.shape[0]), "m": m, "kind": kind, "trees": len(self.estimators_),
                "line": line})
    del log[:-64]
    LOG.info("shira.sklearn: %s: %s", name, line)
    return self
