from __future__ import annotations

from typing import Any

import numpy as np

from . import _sk_dropin_kr as _kr

GPR_TOL = 1e-14
PLAIN_FIRST = -1
LAZY = ("L_", "log_marginal_likelihood_value_")
KEYS = ("_shira_gpr", "_shira_dual", "_shira_gamma", "_shira_ravel", "_shira_stats", "_shira_xs", "_shira_expr")
SAMPLE_ROWS = 1000


def _sample_rows() -> int:
    import os
    v = os.environ.get("SHIRA_GPR_SAMPLE", "")
    return int(v) if v.strip().isdigit() and int(v) >= 2 else SAMPLE_ROWS


_G_DONE = False


def _g():
    global _G_DONE
    import ctypes
    h = _kr._l()
    if not _G_DONE:
        P, I64, I32, D = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
        h.shira_gpr_lml_eval.argtypes = [P, I64, I64, P, I64, D, I32, I32, I32, D, P, I32, D, P, I32, I32, P, P]
        h.shira_gpr_optimize.argtypes = [P, I64, I64, P, I64, D, I32, I32, I32, D, P, I32, D, P, P, P, I32, I32, P, P,
                                         P, P, P]
        h.shira_gpr_lml_eval.restype = h.shira_gpr_optimize.restype = ctypes.c_int
        h.shira_gpr_expr_optimize.argtypes = [P, I64, I64, P, I64, D, P, I32, P, I32, P, P, P, I32, I32, P, P, P, P, I32,
                                              P]
        h.shira_gpr_expr_eval.argtypes = [P, I64, I64, P, I64, D, P, I32, P, I32, P, I32, I32, P, P, P, P]
        h.shira_gpr_expr_var.argtypes = [P, I64, I64, D, P, I32, P, I32, P, P, P, I64, I32, P, P]
        h.shira_gpr_expr_var.restype = ctypes.c_int
        h.shira_gpr_expr_table.argtypes = [P, I64, I64, P, I32, P, I32, I32, P, P]
        h.shira_gpr_expr_predict.argtypes = [P, I64, I64, P, I64, P, I32, P, I32, P, I64, I32, P]
        for f in ("shira_gpr_expr_optimize", "shira_gpr_expr_eval", "shira_gpr_expr_table", "shira_gpr_expr_predict"):
            getattr(h, f).restype = ctypes.c_int
        _G_DONE = True
    return h


def _exact_on() -> bool:
    from ._sk_dropin_glm import _exact
    return bool(_exact())


def _kernel_spec(est: Any) -> dict | str:
    from sklearn.base import clone
    from sklearn.gaussian_process.kernels import RBF, Product, Sum, WhiteKernel
    from sklearn.gaussian_process.kernels import ConstantKernel as C

    kernel = est.kernel
    fitted = C(1.0, constant_value_bounds="fixed") * RBF(1.0, length_scale_bounds="fixed") if kernel is None \
        else clone(kernel)
    core, white, wfirst = fitted, None, False
    if type(fitted) is Sum and WhiteKernel in (type(fitted.k1), type(fitted.k2)):
        wfirst = type(fitted.k1) is WhiteKernel
        core, white = (fitted.k2, fitted.k1) if wfirst else (fitted.k1, fitted.k2)
    parts = (core.k1, core.k2) if type(core) is Product else (core,)
    rbf = [k for k in parts if type(k) is RBF]
    con = [k for k in parts if type(k) is C]
    if len(rbf) != 1 or len(rbf) + len(con) != len(parts) or len(parts) > 2 or type(core) not in (RBF, Product):
        opt = est.optimizer is not None and fitted.n_dims > 0
        if opt and not isinstance(est.optimizer, str):
            return "a callable optimizer (the caller's own function drives stock's obj_func)"
        return {"expr": True, "kernel": fitted, "opt": opt, "c": 1.0, "l": None, "ard": False}
    length = np.asarray(rbf[0].length_scale, dtype=np.float64)
    c = float(con[0].constant_value) if con else 1.0
    if length.ndim > 1 or length.size < 1 or not np.all(np.isfinite(length)) or not np.all(length > 0.0) \
            or not np.isfinite(c) or not c > 0.0:
        return "a length scale or constant stock decides on"
    ard = length.ndim == 1 and length.size > 1
    opt = est.optimizer is not None and fitted.n_dims > 0
    if opt and not isinstance(est.optimizer, str):
        return "a callable optimizer (the caller's own function drives stock's obj_func)"
    pos, c_idx, l_idx, w_idx = 0, -1, -1, -1
    order = ([white] if wfirst else []) + list(parts) + ([white] if white is not None and not wfirst else [])
    for k in order:
        if type(k) is C and not k.hyperparameter_constant_value.fixed:
            c_idx, pos = pos, pos + 1
        if type(k) is RBF and not k.hyperparameter_length_scale.fixed:
            l_idx, pos = pos, pos + int(length.size)
        if type(k) is WhiteKernel and not k.hyperparameter_noise_level.fixed:
            w_idx, pos = pos, pos + 1
    assert pos == fitted.n_dims, (pos, fitted.n_dims)
    w = float(white.noise_level) if white is not None else 0.0
    if not np.isfinite(w) or w < 0.0:
        return "a noise level stock decides on"
    return {"c": c, "l": length.copy() if ard else float(length.reshape(-1)[0]), "ard": ard, "kernel": fitted,
            "opt": opt, "c_idx": c_idx, "l_idx": l_idx, "w_idx": w_idx, "w": w}


def _table_args(sp: dict, xx: np.ndarray) -> tuple:
    if sp["ard"]:
        return np.ascontiguousarray(xx / sp["l"]), 0.5
    return xx, 0.5 / (sp["l"] * sp["l"])


def fit_gpr(est: Any, X: Any, y: Any) -> str | None:
    from sklearn.utils import check_random_state
    from sklearn.utils.validation import validate_data

    from ._sk_dropin_glm import _exact

    for k in KEYS + LAZY:
        est.__dict__.pop(k, None)
    if _exact():
        return "the exact switch (SHIRA_XGB_MODE=ordinary): stock's fit"
    sp = _kernel_spec(est)
    if isinstance(sp, str):
        return sp
    if np.ndim(est.alpha) != 0 or not float(est.alpha) > 0.0 or getattr(est, "n_targets", None) is not None:
        return "alpha per row, alpha 0 or n_targets given (stock decides)"
    try:
        X, y = validate_data(est, X, y, multi_output=True, y_numeric=True, ensure_2d=True, dtype="numeric")
    except Exception as exc:
        return f"input check: {type(exc).__name__}"
    n, p = X.shape
    if sp.get("expr"):
        ex = _expr_encode(sp["kernel"], p)
        if isinstance(ex, str):
            return ex
        sp["rec"], sp["val"] = ex
    elif sp["ard"] and sp["l"].size != p:
        return f"{sp['l'].size} length scales for {p} columns (stock raises its own error)"
    if n > _kr.TABLE_MAX_ROWS or n < 2:
        return f"{n} rows (the table route holds 2 to {_kr.TABLE_MAX_ROWS})"
    ravel = y.ndim == 1
    if est.normalize_y:
        from sklearn.preprocessing._data import _handle_zeros_in_scale
        mean, std = np.mean(y, axis=0), _handle_zeros_in_scale(np.std(y, axis=0), copy=False)
        y = (y - mean) / std
    else:
        shape = (y.shape[1],) if y.ndim == 2 else 1
        mean, std = np.zeros(shape=shape), np.ones(shape=shape)
    yy = np.ascontiguousarray(y.reshape(-1, 1) if ravel else y, dtype=np.float64)
    xx = np.ascontiguousarray(X, dtype=np.float64)
    est._rng = check_random_state(est.random_state)
    if sp.get("expr"):
        why = _fit_expr(est, xx, yy, sp)
    elif sp["opt"]:
        why = _optimise(est, xx, yy, sp)
    else:
        xs, gm = _table_args(sp, xx)
        why = _solve(est, xs, yy, (float(est.alpha) + sp["w"]) / sp["c"], gm)
        est._shira_xs = xs if sp["ard"] else None
    if why:
        return why
    assert est._shira_dual.shape == yy.shape
    c, length, fitted = sp["c"], sp["l"], sp["kernel"]
    est.kernel_ = fitted
    est.X_train_ = np.copy(X) if est.copy_X_train else X
    est.y_train_ = np.copy(y) if est.copy_X_train else y
    est._y_train_mean, est._y_train_std = mean, std
    est.alpha_ = (est._shira_dual[:, 0] if ravel else est._shira_dual) / c
    est._shira_ravel = ravel
    est._shira_gpr = (c, length)
    return None


def _optimise(est: Any, xx: np.ndarray, yy: np.ndarray, sp: dict) -> str | None:
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    fitted = sp["kernel"]
    bounds = np.ascontiguousarray(fitted.bounds, dtype=np.float64)
    starts = [np.asarray(fitted.theta, dtype=np.float64)]
    if est.n_restarts_optimizer > 0:
        if not np.isfinite(bounds).all():
            return "restarts with an infinite bound (stock raises its own error)"
        for _ in range(est.n_restarts_optimizer):
            starts.append(est._rng.uniform(bounds[:, 0], bounds[:, 1]))
    n, m = xx.shape[0], _sample_rows()
    stride = -(-n // m)
    xo, yo = (xx, yy) if stride == 1 else (np.ascontiguousarray(xx[::stride]), np.ascontiguousarray(yy[::stride]))
    best = None
    for th0 in starts:
        run = _run_opt(est, xo, yo, sp, th0, bounds, stride == 1 and len(starts) == 1)
        if isinstance(run, str):
            return run
        if run[3][2] != 0:
            warnings.warn(f"lbfgs failed to converge (status={run[3][2]}): task {run[3][3]}", ConvergenceWarning,
                          stacklevel=2)
        if best is None or run[1] < best[1]:
            best = run
    fitted.theta = best[0]
    fitted._check_bounds_params()
    parts, stack = [], [fitted]
    for _ in range(16):
        if not stack:
            break
        k = stack.pop()
        stack += [k.k2, k.k1] if hasattr(k, "k1") else []
        parts += [] if hasattr(k, "k1") else [k]
    length = np.asarray(next(k.length_scale for k in parts if hasattr(k, "length_scale")), dtype=np.float64)
    sp["l"] = length.copy() if sp["ard"] else float(length.reshape(-1)[0])
    sp["c"] = float(next((k.constant_value for k in parts if hasattr(k, "constant_value")), 1.0))
    sp["w"] = float(next((k.noise_level for k in parts if hasattr(k, "noise_level")), 0.0))
    stats = {"optimiser": [list(map(int, best[3]))], "starts": len(starts), "sample_rows": int(xo.shape[0])}
    xs, gm = _table_args(sp, xx)
    est._shira_xs = xs if sp["ard"] else None
    if stride == 1:
        est.__dict__["log_marginal_likelihood_value_"] = -float(best[1])
        est._shira_dual, est._shira_gamma = best[2] * sp["c"], gm
        est._shira_stats = stats
        if best[4] is not None:
            est.__dict__["L_"] = best[4]
        return None
    if xx.shape[0] <= CHOL_ROWS:
        vals = _values_chol(est, xx, yy, fitted)
        if isinstance(vals, str):
            return vals
        dual, L, f = vals
        est.__dict__["log_marginal_likelihood_value_"] = -f
        est.__dict__["L_"] = L
        est._shira_dual, est._shira_gamma = dual * sp["c"], gm
        est._shira_stats = {**stats, "values": "one Cholesky"}
        return None
    why = _solve(est, xs, yy, (float(est.alpha) + sp["w"]) / sp["c"], gm)
    est._shira_stats = {**stats, **est.__dict__.get("_shira_stats", {})}
    return why


CHOL_ROWS = 20_000


def _values_chol(est: Any, xx: np.ndarray, yy: np.ndarray, kernel: Any):
    n, p = xx.shape
    enc = _expr_encode(kernel, p)
    if isinstance(enc, str):
        return enc
    rec, val = enc
    rv = rec.reshape(-1, 5).copy()
    rv[:, 2:4] = -1
    rv = np.ascontiguousarray(rv.reshape(-1))
    f, dual, L = np.zeros(1), np.empty(yy.shape), np.empty((n, n))
    rc = _g().shira_gpr_expr_eval(xx.ctypes.data, n, p, yy.ctypes.data, yy.shape[1], float(est.alpha), rv.ctypes.data,
                                  rv.size // 5, val.ctypes.data, val.size, None, 0, _kr._threads(), f.ctypes.data,
                                  None, dual.ctypes.data, L.ctypes.data)
    if rc != 0 or not np.isfinite(dual).all():
        return f"gpr values (one Cholesky): rc {rc}"
    return dual, L, float(f[0])


_MATERN_OP = {0.5: 4, 1.5: 5, 2.5: 6}


def _leaf(k: Any, p: int):
    from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, WhiteKernel
    from sklearn.gaussian_process.kernels import ConstantKernel as C
    if type(k) is C:
        return 1, 1, [float(k.constant_value)], {"constant_value": 0}
    if type(k) is WhiteKernel:
        return 2, 1, [float(k.noise_level)], {"noise_level": 0}
    if type(k) in (RBF, Matern):
        nu = float(k.nu) if type(k) is Matern else np.inf
        if not np.isinf(nu) and nu not in _MATERN_OP:
            return f"Matern nu={nu} (stock's Bessel form with a numerical gradient; not on SHIRA)"
        ls = np.atleast_1d(np.asarray(k.length_scale, dtype=np.float64))
        if ls.ndim != 1 or (ls.size != 1 and ls.size != p):
            return f"{ls.size} length scales for {p} columns (stock raises its own error)"
        return (3 if np.isinf(nu) else _MATERN_OP[nu]), int(ls.size), ls.tolist(), {"length_scale": 0}
    if type(k) is RationalQuadratic and np.ndim(k.length_scale) == 0:
        return 7, 1, [float(k.length_scale), float(k.alpha)], {"length_scale": 0, "alpha": 1}
    return f"kernel {type(k).__name__} (not on SHIRA yet)"


def _expr_encode(fitted: Any, p: int):
    from sklearn.gaussian_process.kernels import Product, Sum
    recs, vals, pos, stack = [], [], 0, [(fitted, False)]
    for _ in range(256):
        if not stack:
            break
        k, seen = stack.pop()
        if type(k) in (Sum, Product):
            if not seen:
                stack += [(k, True), (k.k2, False), (k.k1, False)]
            else:
                recs.append([20 if type(k) is Sum else 21, 1, -1, -1, 0])
            continue
        lf = _leaf(k, p)
        if isinstance(lf, str):
            return lf
        op, ld, v, slots = lf
        rec = [op, ld, -1, -1, len(vals)]
        for hp in k.hyperparameters:
            if not hp.fixed:
                rec[2 + slots[hp.name]] = pos
                pos += int(hp.n_elements)
        recs.append(rec)
        vals += v
    if stack or len(recs) > 64 or pos != fitted.n_dims:
        return "a kernel expression deeper than 64 nodes"
    rec = np.ascontiguousarray(np.asarray(recs, dtype=np.int32).reshape(-1))
    val = np.ascontiguousarray(np.asarray(vals, dtype=np.float64))
    return rec, val


def _fit_expr(est: Any, xx: np.ndarray, yy: np.ndarray, sp: dict) -> str | None:
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    fitted, (n, p) = sp["kernel"], xx.shape
    stats: dict = {}
    if sp["opt"]:
        bounds = np.ascontiguousarray(fitted.bounds, dtype=np.float64)
        starts = [np.asarray(fitted.theta, dtype=np.float64)]
        if est.n_restarts_optimizer > 0:
            if not np.isfinite(bounds).all():
                return "restarts with an infinite bound (stock raises its own error)"
            for _ in range(est.n_restarts_optimizer):
                starts.append(est._rng.uniform(bounds[:, 0], bounds[:, 1]))
        stride = -(-n // _sample_rows())
        xo, yo = (xx, yy) if stride == 1 else (np.ascontiguousarray(xx[::stride]), np.ascontiguousarray(yy[::stride]))
        best = None
        for th0 in starts:
            run = _run_expr(est, xo, yo, sp, th0, bounds, 0, stride == 1 and len(starts) == 1)
            if isinstance(run, str):
                return run
            if run[3][2] != 0:
                warnings.warn(f"lbfgs failed to converge (status={run[3][2]}): task {run[3][3]}", ConvergenceWarning,
                              stacklevel=2)
            if best is None or run[1] < best[1]:
                best = run
        stats = {"optimiser": [list(map(int, best[3]))], "starts": len(starts), "sample_rows": int(xo.shape[0])}
        if stride > 1:
            pol = _run_expr(est, xx, yy, sp, best[0], bounds, POLISH_ITER, True)
            if isinstance(pol, str):
                return pol
            best, stride = pol, 1
            stats["polish"] = list(map(int, pol[3]))
        fitted.theta = best[0]
        fitted._check_bounds_params()
        sp["rec"], sp["val"] = _expr_encode(fitted, p)
        if stride == 1:
            est.__dict__["log_marginal_likelihood_value_"] = -float(best[1])
            est._shira_dual, est._shira_expr, est._shira_stats = best[2], (sp["rec"], sp["val"]), stats
            if best[4] is not None:
                est.__dict__["L_"] = best[4]
            return None
    f, dual, L = np.zeros(1), np.empty(yy.shape), np.empty((n, n))
    rec, val = sp["rec"], sp["val"]
    rv = rec.reshape(-1, 5).copy()
    rv[:, 2:4] = -1
    rv = np.ascontiguousarray(rv.reshape(-1))
    rc = _g().shira_gpr_expr_eval(xx.ctypes.data, n, p, yy.ctypes.data, yy.shape[1], float(est.alpha), rv.ctypes.data,
                                  rec.size // 5, val.ctypes.data, val.size, None, 0, _kr._threads(), f.ctypes.data,
                                  None, dual.ctypes.data, L.ctypes.data)
    if rc != 0 or not np.isfinite(dual).all():
        return f"gpr expression values: rc {rc}"
    est.__dict__["log_marginal_likelihood_value_"] = -float(f[0])
    est.__dict__["L_"] = L
    est._shira_dual, est._shira_expr, est._shira_stats = dual, (rec, val), {**stats, "values": "one Cholesky"}
    return None


POLISH_ITER = 5


def _run_expr(est: Any, xx: np.ndarray, yy: np.ndarray, sp: dict, th0: np.ndarray, bounds: np.ndarray,
              maxiter: int = 0, want_l: bool = False):
    n, p = xx.shape
    t, nd = yy.shape[1], int(bounds.shape[0])
    th0 = np.ascontiguousarray(th0, dtype=np.float64)
    lo, hi = np.ascontiguousarray(bounds[:, 0]), np.ascontiguousarray(bounds[:, 1])
    rec, val = sp["rec"], sp["val"]
    theta, f, dual, info = np.empty(nd), np.zeros(1), np.empty((n, t)), np.zeros(4, dtype=np.int32)
    L = np.empty((n, n)) if want_l else None
    rc = _g().shira_gpr_expr_optimize(xx.ctypes.data, n, p, yy.ctypes.data, t, float(est.alpha), rec.ctypes.data,
                                      rec.size // 5, val.ctypes.data, val.size, th0.ctypes.data, lo.ctypes.data,
                                      hi.ctypes.data, nd, _kr._threads(), theta.ctypes.data, f.ctypes.data,
                                      dual.ctypes.data, info.ctypes.data, int(maxiter),
                                      None if L is None else L.ctypes.data)
    if rc != 0 or not np.isfinite(dual).all():
        return f"gpr expression engine: rc {rc} (info {info.tolist()})"
    return theta, float(f[0]), dual, info, L


def _run_opt(est: Any, xx: np.ndarray, yy: np.ndarray, sp: dict, th0: np.ndarray, bounds: np.ndarray,
             want_l: bool = False):
    n, p = xx.shape
    t, nd = yy.shape[1], int(bounds.shape[0])
    assert th0.shape == (nd,) and nd >= 1
    th0 = np.ascontiguousarray(th0, dtype=np.float64)
    lo, hi = np.ascontiguousarray(bounds[:, 0]), np.ascontiguousarray(bounds[:, 1])
    lfix = np.ascontiguousarray(np.atleast_1d(sp["l"]), dtype=np.float64)
    theta, f, dual, info = np.empty(nd), np.zeros(1), np.empty((n, t)), np.zeros(4, dtype=np.int32)
    L = np.empty((n, n)) if want_l else None
    rc = _g().shira_gpr_optimize(xx.ctypes.data, n, p, yy.ctypes.data, t, float(est.alpha), sp["c_idx"],
                                 sp["l_idx"], int(lfix.size), sp["c"], lfix.ctypes.data, sp["w_idx"], sp["w"],
                                 th0.ctypes.data, lo.ctypes.data,
                                 hi.ctypes.data, nd, _kr._threads(), theta.ctypes.data, f.ctypes.data,
                                 dual.ctypes.data, info.ctypes.data, None if L is None else L.ctypes.data)
    if rc != 0 or not np.isfinite(dual).all():
        return f"gpr engine: rc {rc} (info {info.tolist()})"
    return theta, float(f[0]), dual, info, L


def _solve(est: Any, xx: np.ndarray, yy: np.ndarray, alpha: float, gamma: float) -> str | None:
    n, p = xx.shape
    t = yy.shape[1]
    assert n >= 2 and p >= 1 and t >= 1 and alpha > 0.0 and gamma > 0.0
    dual, its, res = np.empty((n, t)), np.zeros(t, dtype=np.int32), np.zeros(t)
    routes, alphas = np.zeros(t, dtype=np.int32), np.full(t, alpha)
    rc = _kr._l().shira_kernel_ridge_fit_any(xx.ctypes.data, n, p, yy.ctypes.data, t, None, 0, gamma, 0.0, 0.0,
                                             alphas.ctypes.data, PLAIN_FIRST, GPR_TOL, _kr.MAX_ITER, _kr._threads(),
                                             dual.ctypes.data, its.ctypes.data, res.ctypes.data, routes.ctypes.data)
    if rc != 0 or not np.isfinite(dual).all():
        return f"engine: rc {rc} (corrections {its.tolist()}, residual {res.tolist()})"
    est._shira_dual, est._shira_gamma = dual, gamma
    est._shira_stats = {"corrections": its.tolist(), "residual": res.tolist(), "routes": routes.tolist()}
    return None


def _lazy(self: Any, name: str) -> Any:
    if name not in LAZY or "_shira_gpr" not in self.__dict__:
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
    from scipy.linalg import cho_solve, cholesky

    K = self.kernel_(self.X_train_)
    K[np.diag_indices_from(K)] += self.alpha
    L = cholesky(K, lower=True, check_finite=False)
    y_train = self.y_train_ if self.y_train_.ndim > 1 else self.y_train_[:, np.newaxis]
    alpha = cho_solve((L, True), y_train, check_finite=False)
    lml = -0.5 * np.einsum("ik,ik->k", y_train, alpha)
    lml -= np.log(np.diag(L)).sum()
    lml -= K.shape[0] / 2 * np.log(2 * np.pi)
    self.__dict__["L_"] = L
    self.__dict__["log_marginal_likelihood_value_"] = lml.sum(axis=-1)
    return self.__dict__[name]


def predict(self: Any, X: Any, return_std: bool = False, return_cov: bool = False) -> Any:
    from sklearn.utils.validation import validate_data

    base = type(self)._shira_base
    if "_shira_gpr" not in self.__dict__ or (return_std and return_cov):
        return base.predict(self, X, return_std=return_std, return_cov=return_cov)
    if return_std or return_cov:
        return _predict_var(self, X, return_cov)
    X = validate_data(self, X, ensure_2d=True, dtype="numeric", reset=False)
    if self.__dict__.get("_shira_expr") is not None:
        rec, val = self._shira_expr
        rec = rec.reshape(-1, 5).copy()
        rec[:, 2:4] = -1
        rec = np.ascontiguousarray(rec.reshape(-1))
        xq, xf = np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(self.X_train_, dtype=np.float64)
        dual = np.ascontiguousarray(self._shira_dual, dtype=np.float64)
        out = np.empty((xq.shape[0], dual.shape[1]))
        rc = _g().shira_gpr_expr_predict(xf.ctypes.data, xf.shape[0], xf.shape[1], dual.ctypes.data, dual.shape[1],
                                         rec.ctypes.data, rec.size // 5, val.ctypes.data, val.size, xq.ctypes.data,
                                         xq.shape[0], _kr._threads(), out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"shira gpr expression predict: rc {rc}")
        return self._y_train_std * (out[:, 0] if self._shira_ravel else out) + self._y_train_mean
    xs = self.__dict__.get("_shira_xs")
    xq = np.ascontiguousarray(X if xs is None else X / self.__dict__["_shira_gpr"][1], dtype=np.float64)
    xf = np.ascontiguousarray(self.X_train_ if xs is None else xs, dtype=np.float64)
    dual = np.ascontiguousarray(self._shira_dual, dtype=np.float64)
    assert xq.shape[1] == xf.shape[1] and dual.shape[0] == xf.shape[0]
    out = np.empty((xq.shape[0], dual.shape[1]))
    rc = _kr._l().shira_kernel_predict_any(xf.ctypes.data, xf.shape[0], xf.shape[1], dual.ctypes.data, dual.shape[1], 0,
                                           self._shira_gamma, 0.0, 0.0, xq.ctypes.data, xq.shape[0], _kr._threads(),
                                           out.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"shira kernel predict: rc {rc}")
    mean = self._y_train_std * (out[:, 0] if self._shira_ravel else out) + self._y_train_mean
    return mean


def _predict_var(self: Any, X: Any, cov: bool) -> Any:
    import warnings

    from sklearn.utils.validation import validate_data
    mean = predict(self, X)
    Xv = validate_data(self, X, ensure_2d=True, dtype="numeric", reset=False)
    xq, xf = np.ascontiguousarray(Xv, dtype=np.float64), np.ascontiguousarray(self.X_train_, dtype=np.float64)
    enc = _expr_encode(self.kernel_, xf.shape[1])
    if isinstance(enc, str):
        return type(self)._shira_base.predict(self, X, return_std=not cov, return_cov=cov)
    rec, val = enc
    rec = rec.reshape(-1, 5).copy()
    rec[:, 2:4] = -1
    rec = np.ascontiguousarray(rec.reshape(-1))
    n, q = xf.shape[0], xq.shape[0]
    L = self.__dict__.get("L_")
    Lc = None if L is None else np.ascontiguousarray(L, dtype=np.float64)
    Lout = np.empty((n, n)) if Lc is None else None
    var = None if cov else np.empty(q)
    cv = np.empty((q, q)) if cov else None
    rc = _g().shira_gpr_expr_var(xf.ctypes.data, n, xf.shape[1], float(self.alpha), rec.ctypes.data, rec.size // 5,
                                 val.ctypes.data, val.size, None if Lc is None else Lc.ctypes.data,
                                 None if Lout is None else Lout.ctypes.data, xq.ctypes.data, q, _kr._threads(),
                                 None if var is None else var.ctypes.data, None if cv is None else cv.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"shira gpr predict variance: rc {rc}")
    if Lout is not None:
        self.__dict__["L_"] = Lout
    if cov:
        y_cov = np.outer(cv, self._y_train_std**2).reshape(*cv.shape, -1)
        return mean, (np.squeeze(y_cov, axis=2) if y_cov.shape[2] == 1 else y_cov)
    neg = var < 0
    if np.any(neg):
        warnings.warn("Predicted variances smaller than 0. Setting those variances to 0.")
        var[neg] = 0.0
    y_var = np.outer(var, self._y_train_std**2).reshape(*var.shape, -1)
    if y_var.shape[1] == 1:
        y_var = np.squeeze(y_var, axis=1)
    return mean, np.sqrt(y_var)


ROUTES = {"sklearn.gaussian_process": {"GaussianProcessRegressor": fit_gpr}}
METHODS = {"GaussianProcessRegressor": {"predict": predict, "__getattr__": _lazy}}
