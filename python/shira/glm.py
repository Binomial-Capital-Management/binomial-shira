from __future__ import annotations

import ctypes
import sys
import threading

import numpy as np

from . import _lib
from ._lib import check, f64, lib, ptr

_P, _I32, _I64, _D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
LOSS_IDS = {"HalfPoissonLoss": 1, "HalfGammaLoss": 2, "HalfTweedieLoss": 3, "HalfTweedieLossIdentity": 4,
            "HalfSquaredError": 5}
_SIGS = {
    "shira_glm_lbfgs": ([_P, _P, _P, _I64, _I32, _I32, _D, _D, _I32, _D, _I32, _I32, _I32, _P, _P, _P], ctypes.c_int),
    "shira_glm_lbfgs_folds": ([_P, _P, _P, _I32, _P, _P, _I32, _I32, _D, _D, _I32, _D, _I32, _I32, _I32, _P, _P, _P],
                              ctypes.c_int),
    "shira_glm_loss_gradient": ([_I32, _D, _P, _P, _P, _I64, _P, _P], ctypes.c_int),
    "shira_glm_newton": ([_P, _P, _P, _I64, _I32, _I32, _D, _D, _I32, _I32, _D, _I32, _P, _P, _P], ctypes.c_int),
    "shira_huber_newton": ([_P, _P, _P, _I64, _I32, _D, _D, _I32, _I32, _D, _I32, _P, _P, _P], ctypes.c_int),
    "shira_quantile_fit": ([_P, _I64, _I64, _P, _P, _D, _D, _I32, _D, _I32, _I32, _P, _P, _P, _P], ctypes.c_int),
}
_NP_CANDS = (("scipy_cblas_dgemv64_", "scipy_cblas_ddot64_", 1), ("cblas_dgemv64_", "cblas_ddot64_", 1),
             ("scipy_cblas_dgemv", "scipy_cblas_ddot", 0), ("cblas_dgemv", "cblas_ddot", 0))
_SP_NAMES = ("ddot_", "dnrm2_", "daxpy_", "dscal_", "dcopy_", "dpotrf_", "dtrtrs_")
_SP_NAMES1 = ("dasum_", "sdot_", "sasum_", "saxpy_", "sscal_")
_DONE: list[int] = []
_LOCK = threading.Lock()
blas_route: dict = {}


def _addr(lb: ctypes.CDLL, name: str) -> int | None:
    sym = getattr(lb, name, None)
    return None if sym is None else ctypes.cast(sym, ctypes.c_void_p).value


def _route_linux(h: ctypes.CDLL) -> None:
    import scipy.linalg
    h.shira_glm_set_numpy_blas.argtypes, h.shira_glm_set_numpy_blas.restype = [_P, _P, _I32], ctypes.c_int
    h.shira_glm_set_scipy_blas.argtypes, h.shira_glm_set_scipy_blas.restype = [_P] * 7, ctypes.c_int
    h.shira_glm_set_scipy_blas1.argtypes, h.shira_glm_set_scipy_blas1.restype = [_P] * 5, ctypes.c_int
    for lb in _lib._bundled("numpy", "libscipy_openblas64"):
        hit = [(g, d, i) for g, d, i in _NP_CANDS if _addr(lb, g) and _addr(lb, d)]
        if hit:
            g, d, i = hit[0]
            assert h.shira_glm_set_numpy_blas(_addr(lb, g), _addr(lb, d), i) == 0
            blas_route["numpy"] = (g, d)
            break
    for lb in _lib._bundled("scipy", "libscipy_openblas"):
        for pre in ("scipy_", ""):
            ptrs, ptrs1 = [_addr(lb, pre + n) for n in _SP_NAMES], [_addr(lb, pre + n) for n in _SP_NAMES1]
            if all(ptrs) and all(ptrs1):
                assert h.shira_glm_set_scipy_blas(*ptrs) == 0 and h.shira_glm_set_scipy_blas1(*ptrs1) == 0
                blas_route["scipy"] = pre + "*"
                break
        if "scipy" in blas_route:
            break


def _l() -> ctypes.CDLL:
    with _LOCK:
        h = lib()
        if id(h) not in _DONE:
            for name, (args, res) in _SIGS.items():
                fn = getattr(h, name)
                fn.argtypes, fn.restype = args, res
            if sys.platform.startswith("linux"):
                _route_linux(h)
            _DONE.append(id(h))
    return h


def _info(a: np.ndarray) -> dict:
    return {"nit": int(a[0]), "status": int(a[1]), "task": (int(a[2]), int(a[3])), "nfev": int(a[4]), "fun": float(a[5]),
            "xw_checks": int(a[6]), "xw_mismatches": int(a[7])}


def fit_glm_lbfgs(x: np.ndarray, y: np.ndarray, sw: np.ndarray | None, coef0: np.ndarray, loss: int,
                  power: float = 0.0, alpha: float = 1.0, fit_intercept: bool = True, tol: float = 1e-4,
                  max_iter: int = 100, threads: int = 1, x_was_f32: bool = False) -> dict:
    assert x.dtype == np.float64 and x.flags.c_contiguous and x.ndim == 2
    n, p = x.shape
    q = p + int(bool(fit_intercept))
    y = f64(y, (n,))
    sw = None if sw is None else f64(sw, (n,))
    coef0 = f64(coef0, (q,))
    coef, info = np.empty(q), np.empty(8)
    check(_l().shira_glm_lbfgs(ptr(x), ptr(y), ptr(sw), n, p, int(loss), float(power), float(alpha),
                               int(bool(fit_intercept)), float(tol), int(max_iter), int(threads), int(bool(x_was_f32)),
                               ptr(coef0), ptr(coef), ptr(info)), "shira_glm_lbfgs")
    return {"coef": coef, **_info(info)}


def fit_glm_newton(x: np.ndarray, y: np.ndarray, sw: np.ndarray | None, coef0: np.ndarray, loss: int,
                   power: float = 0.0, alpha: float = 1.0, fit_intercept: bool = True, max_iter: int = 100,
                   gtol: float = 1e-10, threads: int = 1) -> dict | None:
    assert x.dtype == np.float64 and x.flags.c_contiguous and x.ndim == 2
    n, p = x.shape
    q = p + int(bool(fit_intercept))
    y = f64(y, (n,))
    sw = None if sw is None else f64(sw, (n,))
    coef0 = f64(coef0, (q,))
    coef, info = np.empty(q), np.empty(4)
    rc = _l().shira_glm_newton(ptr(x), ptr(y), ptr(sw), n, p, int(loss), float(power), float(alpha),
                               int(bool(fit_intercept)), int(max_iter), float(gtol), int(threads), ptr(coef0), ptr(coef),
                               ptr(info))
    if rc != 0:
        return None
    return {"coef": coef, "steps": int(info[0]), "objective": float(info[1]), "grad_rel": float(info[2]),
            "status": int(info[3])}


def fit_huber_newton(x: np.ndarray, y: np.ndarray, sw: np.ndarray | None, par0: np.ndarray, epsilon: float = 1.35,
                     alpha: float = 1e-4, fit_intercept: bool = True, max_iter: int = 100, gtol: float = 1e-10,
                     threads: int = 1) -> dict | None:
    assert x.dtype == np.float64 and x.flags.c_contiguous and x.ndim == 2
    n, p = x.shape
    q = p + int(bool(fit_intercept)) + 1
    y = f64(y, (n,))
    sw = None if sw is None else f64(sw, (n,))
    par0 = f64(par0, (q,))
    par, info = np.empty(q), np.empty(4)
    rc = _l().shira_huber_newton(ptr(x), ptr(y), ptr(sw), n, p, float(epsilon), float(alpha), int(bool(fit_intercept)),
                                 int(max_iter), float(gtol), int(threads), ptr(par0), ptr(par), ptr(info))
    if rc != 0:
        return None
    return {"par": par, "steps": int(info[0]), "objective": float(info[1]), "grad_rel": float(info[2]),
            "status": int(info[3])}


def fit_quantile_ipm(x: np.ndarray, y: np.ndarray, w: np.ndarray | None, quantile: float, alpha: float,
                     fit_intercept: bool = True, tol: float = 1e-10, max_iter: int = 200, threads: int = 1) -> dict | None:
    assert x.dtype == np.float64 and x.flags.c_contiguous and x.ndim == 2
    n, p = x.shape
    y = f64(y, (n,))
    w = None if w is None else f64(w, (n,))
    coef, b, it, gap = np.empty(p), ctypes.c_double(), ctypes.c_int32(), ctypes.c_double()
    rc = _l().shira_quantile_fit(ptr(x), n, p, ptr(y), ptr(w), float(quantile), float(alpha), int(bool(fit_intercept)),
                                 float(tol), int(max_iter), int(threads), ptr(coef), ctypes.byref(b), ctypes.byref(it),
                                 ctypes.byref(gap))
    if rc != 0:
        return None
    return {"coef": coef, "intercept": b.value, "iterations": it.value, "gap": gap.value}


def fit_glm_lbfgs_folds(x: np.ndarray, y: np.ndarray, sw: np.ndarray | None, row_lo, row_hi, coef0: np.ndarray,
                        loss: int, power: float = 0.0, alpha: float = 1.0, fit_intercept: bool = True,
                        tol: float = 1e-4, max_iter: int = 100, threads: int = 1, x_was_f32: bool = False) -> dict:
    assert x.dtype == np.float64 and x.flags.c_contiguous and x.ndim == 2
    n, p = x.shape
    q = p + int(bool(fit_intercept))
    lo, hi = np.ascontiguousarray(row_lo, dtype=np.int64), np.ascontiguousarray(row_hi, dtype=np.int64)
    k = lo.size
    assert hi.size == k and k > 0 and lo.min() >= 0 and hi.max() <= n
    y = f64(y, (n,))
    sw = None if sw is None else f64(sw, (n,))
    coef0 = f64(coef0, (k, q))
    coef, info = np.empty((k, q)), np.empty((k, 8))
    check(_l().shira_glm_lbfgs_folds(ptr(x), ptr(y), ptr(sw), p, ptr(lo), ptr(hi), k, int(loss), float(power),
                                     float(alpha), int(bool(fit_intercept)), float(tol), int(max_iter), int(threads),
                                     int(bool(x_was_f32)), ptr(coef0), ptr(coef), ptr(info)), "shira_glm_lbfgs_folds")
    return {"coef": coef, "info": [_info(r) for r in info]}


def loss_gradient(loss: int, power: float, y: np.ndarray, raw: np.ndarray, sw: np.ndarray | None) -> tuple:
    n = y.shape[0]
    y, raw = f64(y, (n,)), f64(raw, (n,))
    sw = None if sw is None else f64(sw, (n,))
    lo, g = np.empty(n), np.empty(n)
    check(_l().shira_glm_loss_gradient(int(loss), float(power), ptr(y), ptr(raw), ptr(sw), n, ptr(lo), ptr(g)),
          "shira_glm_loss_gradient")
    return lo, g


_SIGS_H = {
    "shira_huber_lbfgs": ([_P, _P, _P, _I64, _I32, _D, _D, _I32, _D, _I32, _I32, _P, _P, _P, _P], ctypes.c_int),
    "shira_huber_lbfgs_folds": ([_P, _P, _P, _I32, _P, _P, _I32, _D, _D, _I32, _D, _I32, _I32, _P, _P, _P],
                                ctypes.c_int),
    "shira_huber_loss_grad": ([_P, _P, _P, _I64, _I32, _D, _D, _I32, _P, _P, _P], ctypes.c_int),
    "shira_sgd_plain": ([_P, _P, _P, _I64, _I32, _I32, _P, _P, _P, _P, _P, _P, _P, _P], ctypes.c_int),
    "shira_sgd_loss": ([_I32, _D, _P, _P, _I64, _P, _P], ctypes.c_int),
}
_SIGS.update(_SIGS_H)
SCORE_CB = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)


def fit_huber(x: np.ndarray, y: np.ndarray, sw: np.ndarray, par0: np.ndarray, epsilon: float = 1.35,
              alpha: float = 1e-4, fit_intercept: bool = True, tol: float = 1e-5, max_iter: int = 100,
              threads: int = 1) -> dict:
    assert x.dtype == np.float64 and x.flags.c_contiguous and x.ndim == 2
    n, p = x.shape
    npar = p + int(bool(fit_intercept)) + 1
    y, sw, par0 = f64(y, (n,)), f64(sw, (n,)), f64(par0, (npar,))
    par, info, out = np.empty(npar), np.empty(8), np.empty(n, dtype=np.uint8)
    check(_l().shira_huber_lbfgs(ptr(x), ptr(y), ptr(sw), n, p, float(epsilon), float(alpha), int(bool(fit_intercept)),
                                 float(tol), int(max_iter), int(threads), ptr(par0), ptr(par), ptr(info), ptr(out)),
          "shira_huber_lbfgs")
    return {"par": par, "outliers": out.view(np.bool_), **_info(info)}


def fit_huber_folds(x: np.ndarray, y: np.ndarray, sw: np.ndarray, row_lo, row_hi, par0: np.ndarray,
                    epsilon: float = 1.35, alpha: float = 1e-4, fit_intercept: bool = True, tol: float = 1e-5,
                    max_iter: int = 100, threads: int = 1) -> dict:
    assert x.dtype == np.float64 and x.flags.c_contiguous and x.ndim == 2
    n, p = x.shape
    npar = p + int(bool(fit_intercept)) + 1
    lo, hi = np.ascontiguousarray(row_lo, dtype=np.int64), np.ascontiguousarray(row_hi, dtype=np.int64)
    k = lo.size
    assert hi.size == k and k > 0 and lo.min() >= 0 and hi.max() <= n
    y, sw, par0 = f64(y, (n,)), f64(sw, (n,)), f64(par0, (k, npar))
    par, info = np.empty((k, npar)), np.empty((k, 8))
    check(_l().shira_huber_lbfgs_folds(ptr(x), ptr(y), ptr(sw), p, ptr(lo), ptr(hi), k, float(epsilon), float(alpha),
                                       int(bool(fit_intercept)), float(tol), int(max_iter), int(threads), ptr(par0),
                                       ptr(par), ptr(info)), "shira_huber_lbfgs_folds")
    return {"par": par, "info": [_info(r) for r in info]}


def huber_loss_grad(x, y, sw, par, epsilon, alpha, fit_intercept) -> tuple:
    n, p = x.shape
    par = f64(par)
    y, sw = f64(y, (n,)), f64(sw, (n,))
    grad, loss = np.empty(par.size), np.empty(1)
    check(_l().shira_huber_loss_grad(ptr(x), ptr(y), ptr(sw), n, p, float(epsilon), float(alpha),
                                     int(bool(fit_intercept)), ptr(par), ptr(grad), ptr(loss)), "shira_huber_loss_grad")
    return float(loss[0]), grad


def sgd_plain(x: np.ndarray, y: np.ndarray, sw: np.ndarray, weights: np.ndarray, avg_weights: np.ndarray | None,
              ip: list, dp: list, vmask: np.ndarray, cb, intercept: float, avg_intercept: float) -> tuple:
    f32 = x.dtype == np.float32
    assert x.dtype in (np.float32, np.float64) and x.flags.c_contiguous and x.ndim == 2
    n, p = x.shape
    for a in (y, sw, weights):
        assert a.dtype == x.dtype and a.flags.c_contiguous
    assert y.shape == (n,) and sw.shape == (n,) and weights.shape == (p,) and vmask.shape == (n,)
    assert avg_weights is None or (avg_weights.dtype == x.dtype and avg_weights.shape == (p,))
    ipa, dpa = np.asarray(ip, dtype=np.int64), np.asarray(dp, dtype=np.float64)
    vm = np.ascontiguousarray(vmask, dtype=np.uint8)
    icpt, nit = np.array([intercept, avg_intercept], dtype=np.float64), np.zeros(1, dtype=np.int32)
    fn = SCORE_CB(cb) if cb is not None else None
    rc = _l().shira_sgd_plain(ptr(x), ptr(y), ptr(sw), n, p, int(f32), ptr(weights), ptr(avg_weights), ptr(ipa),
                              ptr(dpa), ptr(vm), ctypes.cast(fn, _P) if fn is not None else None, ptr(icpt), ptr(nit))
    assert rc in (0, 1, 2), f"shira_sgd_plain failed rc={rc}"
    return rc, float(icpt[0]), float(icpt[1]), int(nit[0])


def sgd_loss(loss: int, prm: float, y: np.ndarray, p: np.ndarray) -> tuple:
    n = y.shape[0]
    y, p = f64(y, (n,)), f64(p, (n,))
    lo, g = np.empty(n), np.empty(n)
    check(_l().shira_sgd_loss(int(loss), float(prm), ptr(y), ptr(p), n, ptr(lo), ptr(g)), "shira_sgd_loss")
    return lo, g
