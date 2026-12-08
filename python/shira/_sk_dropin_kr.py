from __future__ import annotations

from typing import Any

import ctypes
import logging
import os
import sys
import warnings

import numpy as np

TABLE_MAX_ROWS = 50_000
GIVEN_MAX_ROWS = 65_536
DENSE_MAX_BYTES = 8 << 30
KIND = {"rbf": 0, "polynomial": 1, "poly": 1, "laplacian": 2, "sigmoid": 3, "cosine": 4, "chi2": 5,
        "additive_chi2": 6}
LANDMARKS, TOL, MAX_ITER = 500, 1e-11, 2000
TRY_ITER = 300
DIRECT_ROWS = {"darwin": (6000, 20000)}.get(sys.platform, (2000, 20000))
EASY_KINDS = (0, 2, 5)
LARGE_LANDMARKS, LARGE_MAX_LANDMARKS = 1000, 4096
LOG = logging.getLogger("shira.sklearn")
_DONE: list = []


def _l():
    from ._lib import lib
    h = lib()
    if not _DONE:
        P, I64, I32, D, U64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_uint64
        h.shira_kernel_ridge_linear.argtypes = [P, I64, I64, P, I64, P, D, I32, P, P]
        h.shira_kernel_ridge_table_fit.argtypes = [P, I64, I64, P, I64, P, I32, D, I32, D, D, I64, D, I32, I32, P, P, P, P]
        h.shira_kernel_ridge_table_walk.argtypes = [P, I64, I64, P, I32, D, I32, D, D, I64, D, I32, I32, P, I64, P, P]
        h.shira_kernel_predict.argtypes = [P, I64, I64, P, I64, I32, D, I32, D, P, I64, I32, P]
        h.shira_kernel_ridge_landmark_fit.argtypes = [P, I64, I64, P, I64, P, I32, D, I32, D, D, I64, I32, U64, I32, P, P, P]
        h.shira_kernel_ridge_fit_any.argtypes = [P, I64, I64, P, I64, P, I32, D, D, D, P, I64, D, I32, I32, P, P, P, P]
        h.shira_kernel_ridge_given_fit.argtypes = [P, I64, P, I64, P, P, I64, D, I32, I32, P, P, P, P]
        h.shira_kernel_given_predict.argtypes = [P, I64, I64, P, I64, I32, P]
        h.shira_kernel_ridge_walk_any.argtypes = [P, I64, I64, P, I32, D, D, D, D, I64, D, I32, I32, P, I64, P, P, P]
        h.shira_kernel_predict_any.argtypes = [P, I64, I64, P, I64, I32, D, D, D, P, I64, I32, P]
        h.shira_kernel_ridge_landmark_fit_any.argtypes = [P, I64, I64, P, I64, P, I32, D, D, D, D, I64, I32, U64, I32, P, P, P]
        h.shira_kernel_ridge_cosine.argtypes = [P, I64, I64, P, I64, P, D, I32, P, P]
        h.shira_kernel_cosine_predict.argtypes = [P, I64, I64, P, I64, I32, P]
        h.shira_kernel_ridge_walk_given.argtypes = [P, I64, P, D, I64, D, I32, I32, P, I64, P, P, P]
        h.shira_kernel_ridge_walk_given.restype = ctypes.c_int
        for f in ("shira_kernel_ridge_linear", "shira_kernel_ridge_table_fit", "shira_kernel_ridge_table_walk",
                  "shira_kernel_predict", "shira_kernel_ridge_landmark_fit", "shira_kernel_ridge_fit_any",
                  "shira_kernel_ridge_given_fit", "shira_kernel_given_predict", "shira_kernel_ridge_walk_any",
                  "shira_kernel_predict_any", "shira_kernel_ridge_landmark_fit_any", "shira_kernel_ridge_cosine",
                  "shira_kernel_cosine_predict"):
            getattr(h, f).restype = ctypes.c_int
        _DONE.append(True)
    return h


def _threads() -> int:
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    return max(1, int(_openmp_effective_n_threads()))


def _real(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def spec(kernel: Any, gamma: Any, degree: Any, coef0: Any, p: int) -> tuple | str:
    assert p > 0
    if not isinstance(kernel, str) or kernel not in KIND:
        return f"kernel {kernel!r} (stock decides)"
    kind, g, pw, c0 = KIND[kernel], 1.0, 3.0, 1.0
    if kind in (0, 1, 2, 3, 5):
        if gamma is None and kind == 5:
            return "chi2 with gamma=None (stock raises)"
        g = 1.0 / p if gamma is None else _real(gamma)
        if g is None or g < 0.0:
            return f"gamma {gamma!r} (stock decides)"
    if kind in (1, 3):
        c0 = _real(coef0)
        if c0 is None:
            return f"coef0 {coef0!r} (stock decides)"
    if kind == 1:
        pw = _real(degree)
        if pw is None:
            return f"degree {degree!r} (stock decides)"
    whole = kind == 1 and 1.0 <= pw <= 16.0 and pw == int(pw)
    return (kind, g, pw, c0, kind in (0, 2, 4, 5) or (whole and c0 >= 0.0))


def _alphas(alpha: Any, t: int) -> np.ndarray | str:
    try:
        a = np.asarray(alpha, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return "alpha (stock decides)"
    if a.size not in (1, t) or not np.isfinite(a).all() or (a < 0.0).any():
        return "alpha: its size or a value (stock decides)"
    return np.ascontiguousarray(np.full(t, a[0]) if a.size == 1 else a)


def direct_rows(easy: bool) -> int:
    raw = os.environ.get("SHIRA_KRR_DIRECT_ROWS", "").strip()
    return int(raw) if raw else DIRECT_ROWS[0 if easy else 1]


def _solve_primal(est, xx, yy, ww, alphas, which: str) -> str | None:
    assert which in ("linear", "cosine")
    n, p = xx.shape
    t = yy.shape[1]
    coef, dual = np.empty((p, t)), np.empty((n, t))
    for a in np.unique(alphas):
        cols = np.flatnonzero(alphas == a)
        ya = np.ascontiguousarray(yy[:, cols])
        ca, da = np.empty((p, cols.size)), np.empty((n, cols.size))
        rc = getattr(_l(), "shira_kernel_ridge_" + which)(xx.ctypes.data, n, p, ya.ctypes.data, cols.size,
                                                          None if ww is None else ww.ctypes.data, float(a),
                                                          _threads(), ca.ctypes.data, da.ctypes.data)
        if rc != 0:
            return f"engine: rc {rc}"
        coef[:, cols], dual[:, cols] = ca, da
    est._shira_kr = (which, coef)
    est._shira_dual = dual
    return None


def _after_solve(est, alphas, routes, rc, its, res) -> str | None:
    if rc != 0:
        why = "no memory, a value that is not a number, or no solution" if rc == -2 else "an input stock refuses"
        return f"engine: rc {rc} ({why}; corrections {its.tolist()}, residual {res.tolist()})"
    if (routes >= 2).any():
        if np.unique(alphas).size > 1:
            return "no Cholesky factor with an alpha per target (stock raises)"
        warnings.warn("Singular matrix in solving dual problem. Using least-squares solution instead.", stacklevel=4)
    est._shira_routes = routes
    return None


def _solve_table(est, xx, yy, ww, alphas, sp) -> str | None:
    n, p = xx.shape
    t = yy.shape[1]
    assert n <= TABLE_MAX_ROWS and len(sp) == 5
    dual, its, res = np.empty((n, t)), np.zeros(t, dtype=np.int32), np.zeros(t)
    routes = np.zeros(t, dtype=np.int32)
    direct = n <= direct_rows(sp[0] in EASY_KINDS) or bool((alphas == 0.0).any())
    rc = _l().shira_kernel_ridge_fit_any(xx.ctypes.data, n, p, yy.ctypes.data, t,
                                         None if ww is None else ww.ctypes.data, sp[0], sp[1], sp[2], sp[3],
                                         alphas.ctypes.data, 0 if direct else LANDMARKS, TOL,
                                         MAX_ITER if sp[4] else TRY_ITER, _threads(), dual.ctypes.data,
                                         its.ctypes.data, res.ctypes.data, routes.ctypes.data)
    why = _after_solve(est, alphas, routes, rc, its, res)
    if why:
        return why
    est._shira_kr = ("table", sp[:4])
    est._shira_dual = dual
    return None


def _solve_given(est, kk, yy, ww, alphas) -> str | None:
    n, t = kk.shape[0], yy.shape[1]
    assert kk.shape == (n, n) and n <= GIVEN_MAX_ROWS
    dual, its, res = np.empty((n, t)), np.zeros(t, dtype=np.int32), np.zeros(t)
    routes = np.zeros(t, dtype=np.int32)
    direct = n <= direct_rows(False) or bool((alphas == 0.0).any())
    rc = _l().shira_kernel_ridge_given_fit(kk.ctypes.data, n, yy.ctypes.data, t,
                                           None if ww is None else ww.ctypes.data, alphas.ctypes.data,
                                           0 if direct else LANDMARKS, TOL, TRY_ITER, _threads(), dual.ctypes.data,
                                           its.ctypes.data, res.ctypes.data, routes.ctypes.data)
    why = _after_solve(est, alphas, routes, rc, its, res)
    if why:
        return why
    est._shira_kr = ("given", None)
    est._shira_dual = dual
    return None


def landmark_count(n: int) -> int:
    raw = os.environ.get("SHIRA_KRR_LANDMARKS", "").strip()
    m = int(raw) if raw else LARGE_LANDMARKS
    if m <= 0:
        raise ValueError(f"SHIRA_KRR_LANDMARKS={raw!r}: a positive integer")
    return min(m, n, LARGE_MAX_LANDMARKS)


def _solve_landmarks(est, xx, yy, ww, alphas, sp) -> str | None:
    n, p = xx.shape
    t = yy.shape[1]
    if np.unique(alphas).size > 1 or not alphas[0] > 0.0:
        return "above 50,000 rows with alpha = 0 or an alpha per target (the landmark route takes one alpha > 0)"
    m = landmark_count(n)
    assert n > TABLE_MAX_ROWS and 1 <= m <= LARGE_MAX_LANDMARKS
    z, beta, rows = np.empty((m, p)), np.empty((m, t)), np.empty(m, dtype=np.int64)
    rc = _l().shira_kernel_ridge_landmark_fit_any(xx.ctypes.data, n, p, yy.ctypes.data, t,
                                                  None if ww is None else ww.ctypes.data, sp[0], sp[1], sp[2], sp[3],
                                                  float(alphas[0]), m, 1, 0, _threads(), z.ctypes.data,
                                                  beta.ctypes.data, rows.ctypes.data)
    if rc != 0:
        return f"engine: landmark rc {rc}"
    LOG.info("shira.sklearn: KernelRidge on %d rows, route \"landmarks\" (%d probability-weighted landmark rows): an "
             "approximation of stock's model, not stock's answer", n, m)
    est._shira_kr = ("landmarks", sp[:4])
    est._shira_dual = beta
    est._shira_z = z
    est.landmark_rows_ = rows
    return None


def _dense(X: Any) -> np.ndarray | str:
    from scipy import sparse
    if not sparse.issparse(X):
        return np.ascontiguousarray(X, dtype=np.float64)
    if X.shape[0] * X.shape[1] * 8 > DENSE_MAX_BYTES:
        return "a sparse X too large to make dense (8 GB)"
    return np.ascontiguousarray(X.toarray(), dtype=np.float64)


def _fit_named(est, X, yy, ww, alphas) -> str | None:
    from scipy import sparse
    n, p = X.shape
    kernel = est.kernel
    if sparse.issparse(X) and kernel in ("chi2", "additive_chi2"):
        return "a chi2 kernel on sparse X (stock raises)"
    xx = _dense(X)
    if isinstance(xx, str):
        return xx
    if kernel in ("linear", "cosine") and (alphas > 0.0).all():
        return _solve_primal(est, xx, yy, ww, alphas, kernel)
    sp = (1, 1.0, 1.0, 0.0, False) if kernel == "linear" else spec(kernel, est.gamma, est.degree, est.coef0, p)
    if isinstance(sp, str):
        return sp
    if sp[0] in (5, 6) and bool((xx < 0.0).any()):
        return "a chi2 kernel with a negative value (stock raises)"
    if n <= TABLE_MAX_ROWS:
        return _solve_table(est, xx, yy, ww, alphas, sp)
    return _solve_landmarks(est, xx, yy, ww, alphas, sp)


def _fit_given(est, X, yy, ww, alphas) -> str | None:
    try:
        k = est._get_kernel(X)
    except Exception as exc:
        return f"kernel table: {type(exc).__name__}"
    from scipy import sparse
    if sparse.issparse(k) or k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] != yy.shape[0]:
        return "a kernel table that is not a dense square of the rows (stock decides)"
    if k.shape[0] > GIVEN_MAX_ROWS:
        return "a caller's kernel table above 65,536 rows"
    return _solve_given(est, np.ascontiguousarray(k, dtype=np.float64), yy, ww, alphas)


def fit_kernel_ridge(est: Any, X: Any, y: Any, sample_weight: Any = None) -> str | None:
    from sklearn.utils.validation import _check_sample_weight, validate_data
    from ._sk_dropin_glm import _exact

    for k in ("_shira_kr", "_shira_dual", "_shira_ravel", "_shira_z", "_shira_routes", "landmark_rows_"):
        est.__dict__.pop(k, None)
    if _exact():
        return "the exact switch (SHIRA_XGB_MODE=ordinary): stock's solve"
    try:
        X, y = validate_data(est, X, y, accept_sparse=("csr", "csc"), multi_output=True, y_numeric=True)
        sw = None if sample_weight is None else _check_sample_weight(sample_weight, X)
    except Exception as exc:
        return f"input check: {type(exc).__name__}"
    ravel = y.ndim == 1
    yy = np.ascontiguousarray(y.reshape(-1, 1) if ravel else y, dtype=np.float64)
    alphas = _alphas(est.alpha, yy.shape[1])
    if isinstance(alphas, str):
        return alphas
    ww = None if sw is None else np.ascontiguousarray(sw, dtype=np.float64)
    given = callable(est.kernel) or (isinstance(est.kernel, str) and est.kernel == "precomputed")
    why = _fit_given(est, X, yy, ww, alphas) if given else _fit_named(est, X, yy, ww, alphas)
    if why:
        return why
    est._shira_ravel = ravel
    est.dual_coef_ = est._shira_dual.ravel() if ravel else est._shira_dual
    est.X_fit_ = est.__dict__.pop("_shira_z") if est._shira_kr[0] == "landmarks" else X
    assert est.dual_coef_.shape[0] == est.X_fit_.shape[0]
    return None


def predict(self: Any, X: Any) -> Any:
    from sklearn.utils.validation import check_is_fitted, validate_data
    route = getattr(self, "_shira_kr", None)
    base = type(self)._shira_base
    if route is None:
        return base.predict(self, X)
    check_is_fitted(self)
    X = validate_data(self, X, accept_sparse=("csr", "csc"), reset=False)
    f32 = getattr(X, "dtype", None) == np.float32 and self.dual_coef_.dtype == np.float32
    if route[0] == "linear":
        coef = route[1][:, 0] if self._shira_ravel else route[1]
        res = np.asarray(X @ coef)
        return res.astype(np.float32) if f32 else res
    dual = np.ascontiguousarray(self._shira_dual, dtype=np.float64)
    t = dual.shape[1]
    if route[0] == "cosine":
        xq, coef = _dense(X), np.ascontiguousarray(route[1], dtype=np.float64)
        if isinstance(xq, str):
            return base.predict(self, X)
        out = np.empty((xq.shape[0], t))
        rc = _l().shira_kernel_cosine_predict(xq.ctypes.data, xq.shape[0], xq.shape[1], coef.ctypes.data, t,
                                              _threads(), out.ctypes.data)
    elif route[0] == "given":
        kq = np.ascontiguousarray(self._get_kernel(X, self.X_fit_), dtype=np.float64)
        if kq.ndim != 2 or kq.shape[1] != dual.shape[0]:
            return base.predict(self, X)
        out = np.empty((kq.shape[0], t))
        rc = _l().shira_kernel_given_predict(kq.ctypes.data, kq.shape[0], kq.shape[1], dual.ctypes.data, t, _threads(),
                                             out.ctypes.data)
    else:
        xq, xf, sp = _dense(X), _dense(self.X_fit_), route[1]
        if isinstance(xq, str) or isinstance(xf, str) or (sp[0] in (5, 6) and bool((xq < 0.0).any())):
            return base.predict(self, X)
        out = np.empty((xq.shape[0], t))
        rc = _l().shira_kernel_predict_any(xf.ctypes.data, xf.shape[0], xf.shape[1], dual.ctypes.data, t, sp[0], sp[1],
                                           sp[2], sp[3], xq.ctypes.data, xq.shape[0], _threads(), out.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"shira kernel predict: rc {rc}")
    res = out[:, 0] if self._shira_ravel else out
    return res.astype(np.float32) if f32 else res


def _walk_primal(xx, yy, ee, alpha: float, which: str, th: int) -> dict:
    p, duals = xx.shape[1], []
    for e in ee:
        e = int(e)
        ya = np.ascontiguousarray(yy[:e].reshape(-1, 1))
        coef, dual = np.empty((p, 1)), np.empty((e, 1))
        rc = getattr(_l(), "shira_kernel_ridge_" + which)(xx.ctypes.data, e, p, ya.ctypes.data, 1, None, float(alpha),
                                                          th, coef.ctypes.data, dual.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"shira_kernel_ridge_{which}: rc {rc}")
        duals.append(dual[:, 0])
    return {"duals": duals, "iterations": np.zeros(ee.size, dtype=np.int32),
            "routes": np.full(ee.size, 4, dtype=np.int32)}


def _walk_given(k, yy, ee, alpha: float, landmarks: int, tol: float, max_iter: int, th: int) -> dict:
    top = int(ee[-1])
    kk = np.ascontiguousarray(np.asarray(k)[:top, :top], dtype=np.float64)
    assert kk.shape == (top, top), "a kernel table of at least the top window's rows"
    duals, its = np.empty(int(ee.sum())), np.zeros(ee.size, dtype=np.int32)
    routes = np.zeros(ee.size, dtype=np.int32)
    rc = _l().shira_kernel_ridge_walk_given(kk.ctypes.data, top, yy.ctypes.data, float(alpha),
                                            0 if top <= direct_rows(False) else int(landmarks), float(tol),
                                            min(int(max_iter), TRY_ITER), th, ee.ctypes.data, ee.size,
                                            duals.ctypes.data, its.ctypes.data, routes.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"shira_kernel_ridge_walk_given: rc {rc} (corrections {its.tolist()})")
    return {"duals": np.split(duals, np.cumsum(ee)[:-1]), "iterations": its, "routes": routes}


def walk(X: Any, y: Any, ends: Any, kernel: Any = "rbf", alpha: float = 1.0, gamma: Any = None, degree: Any = 3,
         coef0: Any = 1, landmarks: int = LANDMARKS, tol: float = TOL, max_iter: int = MAX_ITER,
         threads: int = 0, kernel_params: Any = None) -> dict:
    yy = np.ascontiguousarray(y, dtype=np.float64).ravel()
    ee = np.ascontiguousarray(ends, dtype=np.int64).ravel()
    th = int(threads) or _threads()
    assert ee.size >= 1 and yy.size >= int(ee[-1])
    if callable(kernel):
        from sklearn.metrics.pairwise import pairwise_kernels
        k = pairwise_kernels(np.asarray(X)[:int(ee[-1])], metric=kernel, filter_params=True, **(kernel_params or {}))
        return _walk_given(k, yy, ee, alpha, landmarks, tol, max_iter, th)
    if kernel == "precomputed":
        return _walk_given(X, yy, ee, alpha, landmarks, tol, max_iter, th)
    xx = np.ascontiguousarray(X, dtype=np.float64)
    assert xx.ndim == 2 and yy.size == xx.shape[0]
    if kernel in ("linear", "cosine"):
        return _walk_primal(xx, yy, ee, alpha, kernel, th)
    sp = spec(kernel, gamma, degree, coef0, xx.shape[1])
    if isinstance(sp, str):
        raise ValueError(sp)
    if sp[0] in (5, 6) and bool((xx < 0.0).any()):
        raise ValueError("X contains negative values.")
    duals, its = np.empty(int(ee.sum())), np.zeros(ee.size, dtype=np.int32)
    routes = np.zeros(ee.size, dtype=np.int32)
    if sp[0] not in (0, 2, 4, 5) and int(ee[-1]) <= direct_rows(False):
        landmarks = 0
    rc = _l().shira_kernel_ridge_walk_any(xx.ctypes.data, xx.shape[0], xx.shape[1], yy.ctypes.data, sp[0], sp[1],
                                          sp[2], sp[3], float(alpha), int(landmarks), float(tol),
                                          int(max_iter) if sp[4] else min(int(max_iter), TRY_ITER),
                                          th, ee.ctypes.data, ee.size, duals.ctypes.data,
                                          its.ctypes.data, routes.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"shira_kernel_ridge_walk_any: rc {rc} (corrections {its.tolist()})")
    cut = np.cumsum(ee)[:-1]
    return {"duals": np.split(duals, cut), "iterations": its, "routes": routes}


ROUTES = {"sklearn.kernel_ridge": {"KernelRidge": fit_kernel_ridge}}
METHODS = {"KernelRidge": {"predict": predict}}
