from __future__ import annotations

import ctypes
from collections.abc import Callable

import numpy as np

from ._lib import check, f64, lib, ptr

_P = ctypes.c_void_p
_I32, _D, _INT = ctypes.c_int32, ctypes.c_double, ctypes.c_int
_W = [_P, _I32, _I32, _P, _P, _I32]
_SIGS = {
    "shira_block_totals_many": ([_P, _P, _P, _I32, _P, _I32, _P, _D, _I32, _P], _INT),
    "shira_class_totals_many": ([_P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _D, _I32, _P], _INT),
    "shira_class_diag_many": ([_P, _P, _I32, _P, _I32, _P, _I32, _P, _I32, _P], _INT),
    "shira_ridge_windows": (_W + [_D, _P, _D, _I32, _I32, _P, _P], _INT),
    "shira_enet_windows": (_W + [_D, _D, _P, _D, _D, _I32, _I32, _I32, _P, _P, _P], _INT),
    "shira_cov_windows": (_W + [_I32, _I32, _I32, _P, _P], _INT),
    "shira_pca_windows": (_W + [_I32, _P, _I32, _I32, _I32, _P, _P, _P, _P, _P], _INT),
    "shira_gnb_windows": ([_P, _I32, _I32, _I32, _P, _P, _I32, _P, _D, _I32, _I32, _P, _P, _P], _INT),
    "shira_lda_lsqr_windows": ([_P, _I32, _I32, _I32, _P, _P, _I32, _P, _I32, _I32, _P, _P], _INT),
    "shira_ada_window": ([_P, _I32, _P, _I32, ctypes.c_int64, _P] + [ctypes.c_int64] * 4 + [_D, _I32, _P, _P, _P, _P],
                         _INT),
    "shira_ada_window_clf": ([_P, _I32, _P, _I32, ctypes.c_int64, _P, _I32] + [ctypes.c_int64] * 4 + [_D, _P, _P, _P, _P],
                             _INT),
}
_DONE: list[bool] = []


def _l() -> ctypes.CDLL:
    h = lib()
    if not _DONE:
        for name, (args, res) in _SIGS.items():
            fn = getattr(h, name)
            fn.argtypes, fn.restype = args, res
        _DONE.append(True)
    return h


def _win(lo, hi):
    lo, hi = np.ascontiguousarray(lo, dtype=np.int32), np.ascontiguousarray(hi, dtype=np.int32)
    assert lo.shape == hi.shape and lo.ndim == 1
    return lo, hi, lo.size


def block_totals_many(x: np.ndarray, y: np.ndarray, w: np.ndarray, starts: np.ndarray, ref: np.ndarray,
                      ref_y: float, threads: int = 1) -> np.ndarray:
    x = f64(x)
    n, p = x.shape
    y, w, ref = f64(y, (n,)), f64(w, (n,)), f64(ref, (p,))
    st = np.ascontiguousarray(starts, dtype=np.int64)
    nb = st.size - 1
    out = np.empty((nb, int(lib().shira_totals_len(p))))
    check(_l().shira_block_totals_many(ptr(x), ptr(y), ptr(w), p, ptr(st), nb, ptr(ref), float(ref_y),
                                       int(threads), ptr(out)), "shira_block_totals_many")
    return out


def class_totals_many(x: np.ndarray, y: np.ndarray, labels: np.ndarray, starts: np.ndarray, classes,
                      ref: np.ndarray, ref_y: float, threads: int = 1) -> np.ndarray:
    x = f64(x)
    n, p = x.shape
    y, ref = f64(y, (n,)), f64(ref, (p,))
    lab, cls = np.ascontiguousarray(labels, dtype=np.int64), np.ascontiguousarray(classes, dtype=np.int64)
    st = np.ascontiguousarray(starts, dtype=np.int64)
    nb, k = st.size - 1, cls.size
    out = np.empty((nb, k, int(lib().shira_totals_len(p))))
    check(_l().shira_class_totals_many(ptr(x), ptr(y), ptr(lab), p, ptr(st), nb, ptr(cls), k, ptr(ref),
                                       float(ref_y), int(threads), ptr(out)), "shira_class_totals_many")
    return out


def class_diag_many(x: np.ndarray, labels: np.ndarray, starts: np.ndarray, classes, ref: np.ndarray,
                    threads: int = 1) -> np.ndarray:
    x = f64(x)
    n, p = x.shape
    ref = f64(ref, (p,))
    lab, cls = np.ascontiguousarray(labels, dtype=np.int64), np.ascontiguousarray(classes, dtype=np.int64)
    st = np.ascontiguousarray(starts, dtype=np.int64)
    nb, k = st.size - 1, cls.size
    out = np.empty((nb, k + 2 * k * p))
    check(_l().shira_class_diag_many(ptr(x), ptr(lab), p, ptr(st), nb, ptr(cls), k, ptr(ref), int(threads),
                                     ptr(out)), "shira_class_diag_many")
    return out


def ridge(blocks: np.ndarray, p: int, lo, hi, alpha: float, ref, ref_y: float, sum_mode: int = 1,
          threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(blocks), f64(ref, (p,))
    coef, icpt = np.empty((nw, p)), np.empty(nw)
    check(_l().shira_ridge_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, float(alpha), ptr(refa),
                                   float(ref_y), int(sum_mode), int(threads), ptr(coef), ptr(icpt)),
          "shira_ridge_windows")
    return coef, icpt


def enet(blocks: np.ndarray, p: int, lo, hi, alpha: float, l1_ratio: float, ref, ref_y: float,
         tol: float = 1e-4, sum_mode: int = 1, warm: bool = False, threads: int = 1):
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(blocks), f64(ref, (p,))
    coef, icpt, it = np.empty((nw, p)), np.empty(nw), np.empty(nw, dtype=np.int32)
    check(_l().shira_enet_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, float(alpha), float(l1_ratio),
                                  ptr(refa), float(ref_y), float(tol), int(sum_mode), int(bool(warm)),
                                  int(threads), ptr(coef), ptr(icpt), ptr(it)), "shira_enet_windows")
    return coef, icpt, it


def covariance(blocks: np.ndarray, p: int, lo, hi, ddof: int = 0, sum_mode: int = 1, threads: int = 1):
    lo, hi, nw = _win(lo, hi)
    b = f64(blocks)
    mean, cov = np.empty((nw, p)), np.empty((nw, p, p))
    check(_l().shira_cov_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, int(ddof), int(sum_mode),
                                 int(threads), ptr(mean), ptr(cov)), "shira_cov_windows")
    return mean, cov


def pca(blocks: np.ndarray, p: int, lo, hi, k: int, ref, sum_mode: int = 1, top_only: bool = True,
        threads: int = 1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(blocks), f64(ref, (p,))
    mean, comp, ev, evr, noise = (np.empty((nw, p)), np.empty((nw, k, p)), np.empty((nw, k)),
                                  np.empty((nw, k)), np.empty(nw))
    check(_l().shira_pca_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, int(k), ptr(refa), int(sum_mode),
                                 int(bool(top_only)), int(threads), ptr(mean), ptr(comp), ptr(ev), ptr(evr),
                                 ptr(noise)), "shira_pca_windows")
    return {"mean": mean, "components": comp, "explained_variance": ev, "explained_variance_ratio": evr,
            "noise_variance": noise}


def gaussian_nb(diag_blocks: np.ndarray, k: int, p: int, lo, hi, ref, var_smoothing: float = 1e-9,
                sum_mode: int = 1, threads: int = 1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(diag_blocks), f64(ref, (p,))
    theta, var, prior = np.empty((nw, k, p)), np.empty((nw, k, p)), np.empty((nw, k))
    check(_l().shira_gnb_windows(ptr(b), b.shape[0], k, p, ptr(lo), ptr(hi), nw, ptr(refa), float(var_smoothing),
                                 int(sum_mode), int(threads), ptr(theta), ptr(var), ptr(prior)),
          "shira_gnb_windows")
    return {"theta": theta, "var": var, "class_prior": prior}


def lda_lsqr(class_blocks: np.ndarray, k: int, p: int, lo, hi, ref, sum_mode: int = 1,
             threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(class_blocks), f64(ref, (p,))
    rows = 1 if k == 2 else k
    coef, icpt = np.empty((nw, rows, p)), np.empty((nw, rows))
    check(_l().shira_lda_lsqr_windows(ptr(b), b.shape[0], k, p, ptr(lo), ptr(hi), nw, ptr(refa), int(sum_mode),
                                      int(threads), ptr(coef), ptr(icpt)), "shira_lda_lsqr_windows")
    return coef, icpt


_I64P = _P
_SIGS_MORE = {
    "shira_bayes_ridge_windows": (_W + [_P, _D, _P, _I32, _I32, _P, _P, _P], _INT),
    "shira_ard_windows": (_W + [_P, _D, _P, _I32, _I32, _P, _P, _P, _P], _INT),
    "shira_linreg_windows": (_W + [_I32, _I64P, _P, _D, _I32, _I32, _P, _P, _P, _P], _INT),
    "shira_freg_windows": (_W + [_I32, _I32, _I32, _P, _P, _P], _INT),
    "shira_lars_windows": (_W + [_P, _D, _D, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _P, _P], _INT),
    "shira_tsvd_windows": (_W + [_I32, _P, _I32, _I32, _P, _P, _P, _P], _INT),
    "shira_fa_windows": (_W + [_I32, _P, _P, _I32, _I32, _P, _P, _P, _P], _INT),
    "shira_qda_windows": ([_P, _I32, _I32, _I32, _P, _P, _I32, _P, _I32, _D, _D, _D, _I32, _I32, _P, _P, _P, _P], _INT),
    "shira_lda_svd_windows": ([_P, _I32, _I32, _I32, _P, _P, _I32, _P, _D, _I32, _I32, _P, _P], _INT),
    "shira_lda_eigen_windows": ([_P, _I32, _I32, _I32, _P, _P, _I32, _P, _D, _I32, _I32, _P, _P], _INT),
    "shira_logreg_lbfgs_windows": ([_P, _P, _P, _I32, _P, _I32, _P, _P, _I32, _D, _I32, _D, _I32, _I32, _P, _P, _P],
                                   _INT),
}
_DONE_MORE: list[bool] = []


def _m() -> ctypes.CDLL:
    h = _l()
    if not _DONE_MORE:
        for name, (args, res) in _SIGS_MORE.items():
            fn = getattr(h, name)
            fn.argtypes, fn.restype = args, res
        _DONE_MORE.append(True)
    return h


def _nan(v):
    return float("nan") if v is None else float(v)


def bayes_ridge(blocks, p, lo, hi, ref, ref_y, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6,
                lambda_2=1e-6, alpha_init=None, lambda_init=None, sum_mode=1, threads=1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(blocks), f64(ref, (p,))
    prm = f64([max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, _nan(alpha_init), _nan(lambda_init)])
    coef, icpt, hyp = np.empty((nw, p)), np.empty(nw), np.empty((nw, 3))
    check(_m().shira_bayes_ridge_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, ptr(refa), float(ref_y), ptr(prm),
                                         int(sum_mode), int(threads), ptr(coef), ptr(icpt), ptr(hyp)),
          "shira_bayes_ridge_windows")
    return {"coef": coef, "intercept": icpt, "alpha": hyp[:, 0], "lambda": hyp[:, 1], "n_iter": hyp[:, 2].astype(int)}


def ard(blocks, p, lo, hi, ref, ref_y, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6,
        lambda_2=1e-6, threshold_lambda=1e4, sum_mode=1, threads=1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(blocks), f64(ref, (p,))
    prm = f64([max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, threshold_lambda])
    coef, icpt, lam, hyp = np.empty((nw, p)), np.empty(nw), np.empty((nw, p)), np.empty((nw, 3))
    check(_m().shira_ard_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, ptr(refa), float(ref_y), ptr(prm),
                                 int(sum_mode), int(threads), ptr(coef), ptr(icpt), ptr(lam), ptr(hyp)),
          "shira_ard_windows")
    return {"coef": coef, "intercept": icpt, "lambda": lam, "alpha": hyp[:, 0], "n_iter": hyp[:, 1].astype(int)}


def linreg(blocks, p, lo, hi, n_rows, ref, ref_y, fit_intercept=True, sum_mode=1, threads=1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa, nr = f64(blocks), f64(ref, (p,)), np.ascontiguousarray(n_rows, dtype=np.int64)
    coef, icpt, rank, sing = np.empty((nw, p)), np.empty(nw), np.empty(nw, np.int32), np.empty((nw, p))
    check(_m().shira_linreg_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, int(bool(fit_intercept)), ptr(nr),
                                    ptr(refa), float(ref_y), int(sum_mode), int(threads), ptr(coef), ptr(icpt),
                                    ptr(rank), ptr(sing)), "shira_linreg_windows")
    return {"coef": coef, "intercept": icpt, "rank": rank, "singular": sing}


def f_regression(blocks, p, lo, hi, force_finite=True, sum_mode=1, threads=1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b = f64(blocks)
    r, f, pv = np.empty((nw, p)), np.empty((nw, p)), np.empty((nw, p))
    check(_m().shira_freg_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, int(bool(force_finite)),
                                  int(sum_mode), int(threads), ptr(r), ptr(f), ptr(pv)), "shira_freg_windows")
    return {"r": r, "f": f, "pvalue": pv}


def lars(blocks, p, lo, hi, ref, ref_y, alpha_min=0.0, method="lasso", max_iter=500, sum_mode=1, threads=1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(blocks), f64(ref, (p,))
    coef, icpt, nit = np.empty((nw, p)), np.empty(nw), np.empty(nw, np.int32)
    act, nact, al = np.empty((nw, p), np.int32), np.empty(nw, np.int32), np.empty(nw)
    check(_m().shira_lars_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, ptr(refa), float(ref_y),
                                  float(alpha_min), int(method == "lasso"), int(max_iter), int(sum_mode), int(threads),
                                  ptr(coef), ptr(icpt), ptr(nit), ptr(act), ptr(nact), ptr(al)), "shira_lars_windows")
    return {"coef": coef, "intercept": icpt, "n_iter": nit, "active": [list(a[:k]) for a, k in zip(act, nact)],
            "alpha": al}


def truncated_svd(blocks, p, lo, hi, k, ref, sum_mode=1, threads=1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(blocks), f64(ref, (p,))
    comp, sv, ev, evr = np.empty((nw, k, p)), np.empty((nw, k)), np.empty((nw, k)), np.empty((nw, k))
    check(_m().shira_tsvd_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, int(k), ptr(refa), int(sum_mode),
                                  int(threads), ptr(comp), ptr(sv), ptr(ev), ptr(evr)), "shira_tsvd_windows")
    return {"components": comp, "singular_values": sv, "explained_variance": ev, "explained_variance_ratio": evr}


def factor_analysis(blocks, p, lo, hi, k, ref, max_iter=1000, tol=1e-2, sum_mode=1, threads=1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa, prm = f64(blocks), f64(ref, (p,)), f64([max_iter, tol])
    mean, comp, noise, nit = np.empty((nw, p)), np.empty((nw, k, p)), np.empty((nw, p)), np.empty(nw, np.int32)
    check(_m().shira_fa_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, int(k), ptr(refa), ptr(prm),
                                int(sum_mode), int(threads), ptr(mean), ptr(comp), ptr(noise), ptr(nit)),
          "shira_fa_windows")
    return {"mean": mean, "components": comp, "noise_variance": noise, "n_iter": nit}


def qda(class_blocks, k, p, lo, hi, ref, solver="svd", reg_param=0.0, shrinkage=None, tol=1e-4, sum_mode=1,
        threads=1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(class_blocks), f64(ref, (p,))
    means, scal, rot, pri = np.empty((nw, k, p)), np.empty((nw, k, p)), np.empty((nw, k, p, p)), np.empty((nw, k))
    check(_m().shira_qda_windows(ptr(b), b.shape[0], k, p, ptr(lo), ptr(hi), nw, ptr(refa), 0 if solver == "svd" else 1,
                                 float(reg_param), _nan(shrinkage), float(tol), int(sum_mode), int(threads),
                                 ptr(means), ptr(scal), ptr(rot), ptr(pri)), "shira_qda_windows")
    return {"means": means, "scalings": scal, "rotations": rot, "priors": pri}


def lda_svd(class_blocks, k, p, lo, hi, ref, tol=1e-4, sum_mode=1, threads=1):
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(class_blocks), f64(ref, (p,))
    rows = 1 if k == 2 else k
    coef, icpt = np.empty((nw, rows, p)), np.empty((nw, rows))
    check(_m().shira_lda_svd_windows(ptr(b), b.shape[0], k, p, ptr(lo), ptr(hi), nw, ptr(refa), float(tol),
                                     int(sum_mode), int(threads), ptr(coef), ptr(icpt)), "shira_lda_svd_windows")
    return coef, icpt


def lda_eigen(class_blocks, k, p, lo, hi, ref, shrinkage=None, sum_mode=1, threads=1):
    lo, hi, nw = _win(lo, hi)
    b, refa = f64(class_blocks), f64(ref, (p,))
    rows = 1 if k == 2 else k
    coef, icpt = np.empty((nw, rows, p)), np.empty((nw, rows))
    check(_m().shira_lda_eigen_windows(ptr(b), b.shape[0], k, p, ptr(lo), ptr(hi), nw, ptr(refa), _nan(shrinkage),
                                       int(sum_mode), int(threads), ptr(coef), ptr(icpt)), "shira_lda_eigen_windows")
    return coef, icpt


def logistic_lbfgs(x, y, w, starts, lo, hi, C=1.0, fit_intercept=True, tol=1e-4, max_iter=100, threads=1):
    x = f64(x)
    n, p = x.shape
    y, w = f64(y, (n,)), f64(w, (n,))
    st = np.ascontiguousarray(starts, dtype=np.int64)
    lo, hi, nw = _win(lo, hi)
    coef, icpt, nit = np.empty((nw, p)), np.empty(nw), np.empty(nw, np.int32)
    check(_m().shira_logreg_lbfgs_windows(ptr(x), ptr(y), ptr(w), p, ptr(st), st.size - 1, ptr(lo), ptr(hi), nw,
                                          float(C), int(bool(fit_intercept)), float(tol), int(max_iter), int(threads),
                                          ptr(coef), ptr(icpt), ptr(nit)), "shira_logreg_lbfgs_windows")
    return {"coef": coef, "intercept": icpt, "n_iter": nit}


def ridge_path(blocks, p, lo, hi, alphas, ref, ref_y, sum_mode=1, threads=1):
    h = _l()
    h.shira_ridge_path_windows.argtypes = _W + [_P, _I32, _P, _D, _I32, _I32, _P, _P]
    h.shira_ridge_path_windows.restype = _INT
    lo, hi, nw = _win(lo, hi)
    b, refa, al = f64(blocks), f64(ref, (p,)), f64(alphas)
    coef, icpt = np.empty((nw, al.size, p)), np.empty((nw, al.size))
    check(h.shira_ridge_path_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, ptr(al), al.size, ptr(refa),
                                     float(ref_y), int(sum_mode), int(threads), ptr(coef), ptr(icpt)),
          "shira_ridge_path_windows")
    return coef, icpt


_SIG_LOCK = ([_P, _P, _P, _I32, _P, _P, _I32, _D, _I32, _D, _I32, _I32, _I32, _P, _P, _P, _P], _INT)


def logistic_lbfgs_lockstep(x, y, w, row_lo, row_hi, C=1.0, fit_intercept=True, tol=1e-4, max_iter=100, threads=1,
                            mode=0) -> dict:
    h = _l()
    h.shira_logreg_lbfgs_lockstep.argtypes, h.shira_logreg_lbfgs_lockstep.restype = _SIG_LOCK
    x = f64(x)
    n, p = x.shape
    y, w = f64(y, (n,)), f64(w, (n,))
    rl = np.ascontiguousarray(row_lo, dtype=np.int64)
    rh = np.ascontiguousarray(row_hi, dtype=np.int64)
    nf = int(rl.size)
    assert rh.size == nf and nf > 0, "row_lo / row_hi must have one entry per fold"
    assert int(rl.min()) >= 0 and int(rh.max()) <= n, "fold rows outside x"
    coef, icpt = np.empty((nf, p)), np.empty(nf)
    nit, info = np.empty(nf, np.int32), np.zeros((nf, 4), np.int32)
    check(h.shira_logreg_lbfgs_lockstep(ptr(x), ptr(y), ptr(w), p, ptr(rl), ptr(rh), nf, float(C),
                                        int(bool(fit_intercept)), float(tol), int(max_iter), int(threads), int(mode),
                                        ptr(coef), ptr(icpt), ptr(nit), ptr(info)), "shira_logreg_lbfgs_lockstep")
    return {"coef": coef, "intercept": icpt, "n_iter": nit, "info": info}


def _logistic_start(r: dict, K: int, fit_intercept: bool) -> np.ndarray:
    if K == 2:
        return np.append(r["coef"], r["intercept"]) if fit_intercept else np.asarray(r["coef"], dtype=np.float64)
    w = np.ascontiguousarray(np.asarray(r["coef"]).T).ravel()
    return np.concatenate([w, np.asarray(r["intercept"])]) if fit_intercept else w


WARM_STOP_DIV = 5.0


def logistic_walk(X: np.ndarray, y: np.ndarray, folds: list, C: float = 1.0, fit_intercept: bool = True, tol: float = 1e-4,
                  max_iter: int = 100, warm: bool = True, nthread: int | None = None) -> dict:
    import time

    from . import _threads
    from . import logistic as lg

    assert X.ndim == 2 and y.shape == (X.shape[0],) and len(folds) >= 1 and C > 0
    classes = np.unique(y)
    K = int(classes.size)
    assert K >= 2, "one class in y"
    Xf = np.ascontiguousarray(X, dtype=np.float64)
    yk = np.searchsorted(classes, y).astype(np.float64)
    th = int(nthread or _threads.env_budget())
    out: dict = {"classes": classes, "proba": [], "coef": [], "intercept": [], "n_iter": []}
    start = None
    stop = tol / WARM_STOP_DIV if warm else tol
    assert stop > 0.0
    t0 = time.perf_counter()
    for lo, hi, a, b in folds:
        assert 0 <= lo < hi <= a < b <= X.shape[0], (lo, hi, a, b)
        assert np.unique(yk[lo:hi]).size == K, f"fold [{lo}, {hi}) does not hold every class of y"
        xs, ys, w = Xf[lo:hi], yk[lo:hi], np.ones(hi - lo)
        if K == 2:
            r = lg.fit_logistic_lbfgs_fused(xs, ys, w, C, fit_intercept, stop, max_iter, th, start=start)
        else:
            r = lg.fit_logistic_multi_lbfgs_fused(xs, ys, w, K, C, fit_intercept, stop, max_iter, th, start=start)
        start = _logistic_start(r, K, fit_intercept) if warm else None
        z = Xf[a:b] @ np.atleast_2d(r["coef"]).T + np.atleast_1d(r["intercept"])
        if K == 2:
            p1 = 1.0 / (1.0 + np.exp(-z[:, 0]))
            proba = np.column_stack([1.0 - p1, p1])
        else:
            e = np.exp(z - z.max(axis=1, keepdims=True))
            proba = e / e.sum(axis=1, keepdims=True)
        for key, v in (("proba", proba), ("coef", r["coef"]), ("intercept", r["intercept"]), ("n_iter", r["n_iter"])):
            out[key].append(v)
    out["seconds"] = time.perf_counter() - t0
    return out


STATS_MODELS = ("gaussian_nb", "lda_svd", "lda_lsqr", "lda_eigen", "qda")
_STATS_PARAMS = {"gaussian_nb": ("var_smoothing",), "lda_svd": ("tol",), "lda_lsqr": (), "lda_eigen": ("shrinkage",),
                 "qda": ("reg_param", "tol")}
STATS_REF_ROWS = 4096


def _stats_blocks(folds: list, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for lo, hi, a, b in folds:
        assert 0 <= lo < hi <= a < b <= n, (lo, hi, a, b)
    edges = np.unique(np.array([v for f in folds for v in f[:2]], dtype=np.int64))
    lo = np.searchsorted(edges, [f[0] for f in folds]).astype(np.int32)
    hi = np.searchsorted(edges, [f[1] for f in folds]).astype(np.int32)
    assert edges.size >= 2 and bool((lo < hi).all())
    return edges, lo, hi


GBL_WALK_KEYS = ("objective", "n_estimators", "eta", "learning_rate", "lambda", "reg_lambda", "alpha", "reg_alpha",
                 "updater", "feature_selector", "base_score")


def gblinear_walk(X: np.ndarray, y: np.ndarray, folds: list, params: dict | None = None, nthread: int | None = None,
                  sample_weight: np.ndarray | None = None) -> dict:
    import time

    from shira_cpp import xgb_linear_cpp

    from . import _threads

    t0 = time.perf_counter()
    p = dict(params or {})
    extra = sorted(set(p) - set(GBL_WALK_KEYS))
    assert not extra, f"gblinear_walk does not take {extra}"
    assert X.ndim == 2 and y.shape == (X.shape[0],) and len(folds) >= 1
    th = int(nthread or _threads.env_budget())
    obj = str(p.get("objective", "reg:squarederror"))
    rounds = int(p.get("n_estimators", 100))
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    assert w is None or w.shape == y.shape
    if obj != "reg:squarederror":
        from . import xgboost as sx

        q = {k: v for k, v in p.items() if k != "n_estimators"}
        q.update(booster="gblinear", objective=obj, nthread=th)
        pred = []
        for lo, hi, a, b in folds:
            ww = None if w is None else w[lo:hi]
            bst = sx.train(q, sx.DMatrix(X[lo:hi], y[lo:hi], weight=ww, nthread=th), rounds)
            pred.append(bst.predict(sx.DMatrix(X[a:b], nthread=th)))
        return {"pred": pred, "seconds": time.perf_counter() - t0, "route": "the drop-in per window"}
    eta = float(p.get("eta", p.get("learning_rate", 0.5)))
    lam = float(p.get("lambda", p.get("reg_lambda", 0.0)))
    alpha = float(p.get("alpha", p.get("reg_alpha", 0.0)))
    assert str(p.get("updater", "shotgun")) in ("shotgun", "coord_descent") and \
        str(p.get("feature_selector", "cyclic")) == "cyclic", "gblinear_walk: the cyclic updaters"
    edges, lo, hi = _stats_blocks(folds, X.shape[0])
    a0, a1 = int(edges[0]), int(edges[-1])
    xd = np.nan_to_num(np.asarray(X[a0:a1], dtype=np.float64), nan=0.0)
    yd = np.asarray(y[a0:a1], dtype=np.float64)
    wd = np.ones(a1 - a0) if w is None else w[a0:a1]
    nf = X.shape[1]
    tot = block_totals_many(xd, yd, wd, edges - a0, np.zeros(nf), 0.0, threads=th)
    pred = []
    for k, (_, _, a, b) in enumerate(folds):
        t = tot[int(lo[k]):int(hi[k])].sum(axis=0)
        base = np.float32(t[1] / t[0]) if "base_score" not in p else np.float32(p["base_score"])
        coef, bias = xgb_linear_cpp.linear_sums(t, nf, float(base), eta, lam, alpha, rounds)
        xt = np.nan_to_num(np.asarray(X[a:b], dtype=np.float64), nan=0.0)
        pred.append(float(base) + bias + xt @ coef.astype(np.float64))
    return {"pred": pred, "seconds": time.perf_counter() - t0, "route": "the sums of the blocks",
            "blocks": int(edges.size - 1)}


def _stats_fit(model: str, Xf: np.ndarray, yi: np.ndarray, K: int, edges: np.ndarray, lo: np.ndarray, hi: np.ndarray,
               p: dict, th: int) -> dict:
    d = Xf.shape[1]
    ref = Xf[edges[0]:min(edges[0] + STATS_REF_ROWS, edges[1])].mean(axis=0)
    cls = np.arange(K)
    if model == "gaussian_nb":
        diag = class_diag_many(Xf, yi, edges, cls, ref, threads=th)
        r = gaussian_nb(diag, K, d, lo, hi, ref, var_smoothing=float(p.get("var_smoothing", 1e-9)), threads=th)
        return {"theta_": r["theta"], "var_": r["var"], "class_prior_": r["class_prior"]}
    tot = class_totals_many(Xf, yi.astype(np.float64), yi, edges, cls, ref, 0.0, threads=th)
    if model == "qda":
        r = qda(tot, K, d, lo, hi, ref, reg_param=float(p.get("reg_param", 0.0)), tol=float(p.get("tol", 1e-4)),
                threads=th)
        return {"means_": r["means"], "scalings_": r["scalings"], "rotations_": r["rotations"], "priors_": r["priors"]}
    if model == "lda_svd":
        coef, icpt = lda_svd(tot, K, d, lo, hi, ref, tol=float(p.get("tol", 1e-4)), threads=th)
    elif model == "lda_eigen":
        coef, icpt = lda_eigen(tot, K, d, lo, hi, ref, shrinkage=p.get("shrinkage"), threads=th)
    else:
        coef, icpt = lda_lsqr(tot, K, d, lo, hi, ref, threads=th)
    return {"coef_": coef, "intercept_": icpt}


def _stats_estimator(model: str, classes: np.ndarray, d: int, p: dict, fit: dict, k: int) -> object:
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB

    if model == "gaussian_nb":
        est = GaussianNB(**p)
    elif model == "qda":
        est = QuadraticDiscriminantAnalysis(**p)
    else:
        est = LinearDiscriminantAnalysis(solver=model[4:], **p)
    for name, v in fit.items():
        setattr(est, name, list(v[k]) if model == "qda" and name in ("scalings_", "rotations_") else v[k])
    est.classes_, est.n_features_in_ = classes, d
    return est


def stats_walk(X: np.ndarray, y: np.ndarray, folds: list, model: str = "gaussian_nb", params: dict | None = None,
               nthread: int | None = None) -> dict:
    import time

    from . import _threads

    assert model in STATS_MODELS, model
    p = dict(params or {})
    extra = sorted(set(p) - set(_STATS_PARAMS[model]))
    assert not extra, f"stats_walk({model}) does not take {extra}"
    assert X.ndim == 2 and y.shape == (X.shape[0],) and len(folds) >= 1
    t0 = time.perf_counter()
    classes, yi = np.unique(y, return_inverse=True)
    K, yi = int(classes.size), np.ascontiguousarray(yi, dtype=np.int64)
    assert K >= 2, "one class in y"
    Xf = np.ascontiguousarray(X, dtype=np.float64)
    edges, lo, hi = _stats_blocks(folds, X.shape[0])
    held = np.cumsum([np.bincount(yi[a:b], minlength=K) for a, b in zip(edges[:-1], edges[1:])], axis=0)
    held = np.vstack([np.zeros((1, K), dtype=held.dtype), held])
    for k, f in enumerate(folds):
        assert bool((held[hi[k]] > held[lo[k]]).all()), f"fold [{f[0]}, {f[1]}) does not hold every class of y"
    fit = _stats_fit(model, Xf, yi, K, edges, lo, hi, p, int(nthread or _threads.env_budget()))
    t1 = time.perf_counter()
    proba = [_stats_estimator(model, classes, X.shape[1], p, fit, k).predict_proba(Xf[f[2]:f[3]])
             for k, f in enumerate(folds)]
    assert len(proba) == len(folds)
    return {"classes": classes, "proba": proba, "fit": fit, "blocks": int(edges.size - 1), "t_fit": t1 - t0,
            "seconds": time.perf_counter() - t0}


TABLE_MAX_LEAVES = 4096
BOOST_FAMILIES = ("xgboost", "lightgbm", "sklearn_gb", "sklearn_hgb", "catboost")
_MONO = {"xgboost": "monotone_constraints", "lightgbm": "monotone_constraints", "sklearn_gb": "monotonic_cst",
         "sklearn_hgb": "monotonic_cst", "catboost": "monotone_constraints"}
FOREST_MODELS = ("random_forest", "extra_trees")
SINGLE_TREE_MODELS = ("extra_tree", "decision_tree")
SINGLE_TREE_CLASSIFIERS = ("extra_tree_classifier", "decision_tree_classifier")
_LGB_L2 = ("regression", "regression_l2", "l2", "mean_squared_error", "mse")
_LGB_LAST: dict = {"model": None}


def _lgb_mono_signs(p: dict, nf: int) -> np.ndarray | None:
    mono = p.get("monotone_constraints")
    flat = ([v for v in str(mono).strip("()[] ").split(",") if v.strip()] if isinstance(mono, str) else list(mono or []))
    if not any(float(v) != 0 for v in flat):
        return None
    signs = np.array([int(float(v)) for v in flat], dtype=np.int32)
    assert signs.size == nf and np.isin(signs, (-1, 0, 1)).all(), "monotone_constraints: one of -1 / 0 / 1 per feature"
    return signs


def _lgb_mono_tree(model: object, signs: np.ndarray, nl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    info = model.booster_.dump_model()["tree_info"]
    T, maxn = len(info), int(2 * int(nl.max()) - 1)
    assert T == nl.shape[0] and maxn >= 1
    tree, count = np.zeros((T, maxn, 4), dtype=np.int32), np.zeros(T, dtype=np.int32)
    for t, ti in enumerate(info):
        k = int(ti["num_leaves"])
        ni = k - 1
        assert k == int(nl[t]), "a leaf of the shape fit holds no row"
        count[t] = 2 * k - 1
        tree[t, ni:ni + k, 0] = np.arange(k)
        stack = [ti["tree_structure"]]
        for _ in range(2 * k + 1):
            if not stack:
                break
            nd = stack.pop()
            if "split_index" not in nd:
                continue
            kids = [int(c["split_index"]) if "split_index" in c else ni + int(c["leaf_index"])
                    for c in (nd["left_child"], nd["right_child"])]
            tree[t, int(nd["split_index"])] = (-1, kids[0], kids[1], int(signs[int(nd["split_feature"])]))
            stack.extend((nd["left_child"], nd["right_child"]))
        assert not stack
    return tree, count


def _id_array(leaf: np.ndarray, wide: bool = False) -> tuple[np.ndarray, np.ndarray]:
    assert leaf.ndim == 2 and leaf.shape[0] >= 1 and int(leaf.min()) >= 0
    nl = (leaf.max(axis=0) + 1).astype(np.int32)
    assert wide or int(nl.max()) <= 65536, f"{int(nl.max())} leaves in one tree: over the 2-byte leaf id"
    dt = np.uint8 if int(nl.max()) <= 256 else np.uint16 if int(nl.max()) <= 65536 else np.uint32
    return np.ascontiguousarray(leaf.T, dtype=dt), nl


def _sk_ids(model, trees: list, Xf: np.ndarray, wide: bool = False) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(model.apply(Xf)).reshape(Xf.shape[0], -1).astype(np.int64)
    assert a.shape[1] == len(trees)
    out = np.empty(a.shape, dtype=np.int64)
    for t, est in enumerate(trees):
        leaf = est.tree_.children_left == -1
        lut = np.where(leaf, np.cumsum(leaf) - 1, -1)
        out[:, t] = lut[a[:, t]]
    return _id_array(out, wide)


def _hgb_ids(m, Xf: np.ndarray, th: int) -> tuple[np.ndarray, np.ndarray]:
    from shira_cpp import product_cpp

    preds = [pr[0] for pr in m._predictors]
    assert len(preds) >= 1 and all(len(pr) == 1 for pr in m._predictors), "one tree per iteration (regression)"
    assert not any(bool(pr.nodes["is_categorical"].any()) for pr in preds), "categorical splits are not supported"
    count = np.array([pr.nodes.size for pr in preds], dtype=np.int32)
    nodes = np.zeros((len(preds), int(count.max()), 5), dtype=np.int32)
    for t, pr in enumerate(preds):
        nd, c = pr.nodes, int(count[t])
        nodes[t, :c, 0] = np.where(nd["is_leaf"].astype(bool), -1, nd["feature_idx"])
        nodes[t, :c, 1] = nd["bin_threshold"].astype(np.int32) + 1
        nodes[t, :c, 2] = nd["missing_go_to_left"]
        nodes[t, :c, 3] = nd["left"]
        nodes[t, :c, 4] = nd["right"]
    binned = m._bin_mapper.transform(Xf)
    codes = binned.astype(np.uint16) + 1
    codes[binned == m._bin_mapper.missing_values_bin_idx_] = 0
    return product_cpp.leaf_ids(np.ascontiguousarray(codes), nodes, count, nthread=th)


def _grow_shapes(Xf: np.ndarray, yf: np.ndarray, lo: int, hi: int, p: dict, th: int,
                 family: str = "xgboost", w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    sw = {} if w is None else {"sample_weight": w[lo:hi]}
    import os
    import warnings

    if family == "catboost":
        return _cat_shapes(Xf, yf, lo, hi, p, th, w)
    if family == "lightgbm":
        from . import lightgbm as slg

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = slg.LGBMRegressor(**p).fit(Xf[lo:hi], yf[lo:hi], **sw)
            _LGB_LAST["model"] = m
            return _id_array(np.asarray(m.predict(Xf, pred_leaf=True)).reshape(Xf.shape[0], -1).astype(np.int64))
    if family == "sklearn_hgb":
        from . import sklearn as ssk

        saved = os.environ.get("SHIRA_HGB_MODE")
        os.environ["SHIRA_HGB_MODE"] = "ordinary"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return _hgb_ids(ssk.HistGradientBoostingRegressor(**p).fit(Xf[lo:hi], yf[lo:hi], **sw), Xf, th)
        finally:
            if saved is None:
                os.environ.pop("SHIRA_HGB_MODE", None)
            else:
                os.environ["SHIRA_HGB_MODE"] = saved
    if family in ("sklearn_gb", *FOREST_MODELS, *SINGLE_TREE_MODELS, *SINGLE_TREE_CLASSIFIERS):
        from . import sklearn as ssk

        cls = {"sklearn_gb": ssk.GradientBoostingRegressor, "random_forest": ssk.RandomForestRegressor,
               "extra_trees": ssk.ExtraTreesRegressor, "extra_tree": ssk.ExtraTreeRegressor,
               "extra_tree_classifier": ssk.ExtraTreeClassifier,
               "decision_tree": ssk.DecisionTreeRegressor,
               "decision_tree_classifier": ssk.DecisionTreeClassifier}[family]
        m = cls(**p).fit(Xf[lo:hi], yf[lo:hi], **sw)
        single = family in SINGLE_TREE_MODELS + SINGLE_TREE_CLASSIFIERS
        trees = [e[0] for e in m.estimators_] if family == "sklearn_gb" else [m] if single \
            else list(m.estimators_)
        return _sk_ids(m, trees, Xf, wide=single)
    from . import xgboost as sx

    if p.get("tree_method") == "exact":
        q, rounds = _xgb_train_params(p, th)
        dm = sx.DMatrix(Xf[lo:hi], yf[lo:hi], weight=None if w is None else w[lo:hi], nthread=th)
        why = sx._exact_reason(q, dm, rounds, [], {})
        assert why is None, f"boosted_walk tree_method exact: {why}"
        sm, _ = sx._exact_fit(q, dm, rounds)
        ids, nl = sx._sm_leaf_ids(sm, Xf, th, clamp=False)
        assert ids.shape == (nl.size, Xf.shape[0])
        return ids, nl
    if _xgb_multi(family, p):
        return _xgb_multi_shapes(Xf, yf, lo, hi, p, th, w)
    saved = os.environ.get("SHIRA_XGB_CUTS")
    os.environ["SHIRA_XGB_CUTS"] = "stock"
    try:
        m = sx.XGBRegressor(**p).fit(Xf[lo:hi], yf[lo:hi], **sw)
    finally:
        if saved is None:
            os.environ.pop("SHIRA_XGB_CUTS", None)
        else:
            os.environ["SHIRA_XGB_CUTS"] = saved
    sm = m.get_booster().shira_model
    assert sm is not None, "the shape fit ran on stock XGBoost (no SHIRA model)"
    ids, nl = sx._sm_leaf_ids(sm, Xf, th, clamp=True)
    assert ids.shape == (nl.size, Xf.shape[0])
    return ids, nl


def _leaf_rule(family: str, p: dict) -> tuple[str, float, float, float, float]:
    mono = p.get(_MONO[family])
    flat = list(mono.values()) if isinstance(mono, dict) else (
        [v for v in str(mono).strip("()[] ").split(",") if v.strip()] if isinstance(mono, str) else list(mono or []))
    assert family == "lightgbm" or all(float(v) == 0 for v in flat), \
        "monotone constraints: re-solved leaf values would not keep them"
    if family == "catboost":
        return _cat_leaf_rule(p)
    if family == "sklearn_hgb":
        assert p.get("loss", "squared_error") == "squared_error", "boosted_walk takes HistGradientBoosting's squared error only"
        return "reg:squarederror", float(p.get("learning_rate", 0.1)), float(p.get("l2_regularization", 0.0)), 0.0, 0.0
    if family == "lightgbm":
        assert p.get("objective", "regression") in _LGB_L2, "boosted_walk takes LightGBM's squared error only"
        assert float(p.get("reg_alpha", p.get("lambda_l1", 0.0))) == 0.0, "L1 leaf shrinkage is not supported"
        mds = float(p.get("max_delta_step", 0.0))
        return ("reg:squarederror", float(p.get("learning_rate", 0.1)), float(p.get("reg_lambda", p.get("lambda_l2", 0.0))),
                float(p.get("min_child_weight", p.get("min_sum_hessian_in_leaf", 1e-3))), mds if mds > 0 else 0.0)
    if family == "sklearn_gb":
        assert p.get("loss", "squared_error") == "squared_error", "boosted_walk takes GradientBoosting's squared error only"
        assert float(p.get("subsample", 1.0)) == 1.0, "a row-subsampled GradientBoosting has no fixed-shape value rule here"
        return "reg:squarederror", float(p.get("learning_rate", 0.1)), 0.0, 0.0, 0.0
    obj = p.get("objective", "reg:squarederror")
    return (obj, float(p.get("learning_rate", p.get("eta", 0.3))), float(p.get("reg_lambda", p.get("lambda", 1.0))),
            float(p.get("min_child_weight", 1.0)), float(p.get("max_delta_step", 0.7 if obj == "count:poisson" else 0.0)))


def _family_params(family: str, p: dict) -> str:
    if family == "catboost":
        return _cat_params(p)
    if family != "sklearn_hgb":
        return ""
    asked = p.get("early_stopping", "auto")
    if asked is False:
        return ""
    if asked is True:
        return (f"HistGradientBoosting: early stopping as asked (True) by scikit-learn's own rule in every regrow fit; "
                f"that fit's tree count (at most max_iter = {p.get('max_iter', 100)}) is kept until the next regrow, and "
                f"every fold re-solves the values of those trees on its window")
    p["early_stopping"] = False
    return (f"HistGradientBoosting: early stopping off inside the walk (asked: {asked!r}); every fold re-solves the "
            f"values of all max_iter = {p.get('max_iter', 100)} trees on its window; early_stopping=True turns it on")


def _xgb_rank_groups(family: str, p: dict, qid: object, folds: list, n: int, wf: np.ndarray | None) -> np.ndarray | None:
    if family != "xgboost" or str(p.get("objective", "")) != "rank:ndcg":
        assert qid is None or str(p.get("objective", "")).startswith("rank:"), "qid goes with a ranking objective"
        assert not str(p.get("objective", "")).startswith("rank:"), "boosted_walk takes rank:ndcg of the ranking objectives"
        return None
    from . import xgboost as sx

    assert qid is not None, "rank:ndcg needs qid (every row's query id)"
    q = np.asarray(qid)
    assert q.shape == (n,), "qid: one id per row of X"
    edges = np.concatenate([[0], np.flatnonzero(q[1:] != q[:-1]) + 1, [n]]).astype(np.int64)
    assert np.unique(q).size == edges.size - 1, "qid: the rows of a query must be consecutive"
    assert wf is None, "rank:ndcg in the walk: row weights are not taken (XGBoost weights queries)"
    assert str(p.get("lambdarank_pair_method", "topk")) == "topk" and not sx._flag(p, "lambdarank_unbiased", False), \
        "rank:ndcg in the walk: topk pairs, not unbiased"
    assert int(p.get("num_parallel_tree", 1)) == 1, "rank:ndcg in the walk: one tree a round"
    marks = set(edges.tolist())
    for f in folds:
        assert all(v in marks for v in f), f"fold {f}: every edge must be a query boundary"
    return edges


def _xgb_dart_refit_walk(Xf: np.ndarray, yf: np.ndarray, folds: list, p: dict, wf: np.ndarray | None, th: int) -> dict:
    import time

    from . import xgboost as sx

    q = dict(p, n_jobs=int(th))
    preds = []
    t0 = time.perf_counter()
    for lo, hi, a, b in folds:
        sw = {} if wf is None else {"sample_weight": wf[lo:hi]}
        m = sx.XGBRegressor(**q).fit(Xf[lo:hi], yf[lo:hi], **sw)
        assert sx.last_backend == "shira", "the dart fit of a window ran on stock XGBoost"
        preds.append(np.asarray(m.predict(Xf[a:b]), dtype=np.float64))
    t = time.perf_counter() - t0
    assert len(preds) == len(folds)
    return {"pred": preds, "regrows": len(folds), "method": "refit", "t_regrow": t, "t_folds": 0.0, "t_solve": 0.0,
            "t_fold_ms": 0.0, "reason": ("booster dart with drops: every window is its own fit by the drop-in's default "
                                         "dart route (its tree weights move with every round's drop set)")}


def _xgb_rank_refit_walk(Xf: np.ndarray, yf: np.ndarray, folds: list, p: dict, qid: object, n: int) -> dict:
    import time

    from . import xgboost as sx

    assert qid is not None, "rank:pairwise needs qid (every row's query id)"
    q = np.asarray(qid)
    assert q.shape == (n,), "qid: one id per row of X"
    edges = np.concatenate([[0], np.flatnonzero(q[1:] != q[:-1]) + 1, [n]]).astype(np.int64)
    assert np.unique(q).size == edges.size - 1, "qid: the rows of a query must be consecutive"
    marks = set(edges.tolist())
    preds = []
    t0 = time.perf_counter()
    for f in folds:
        assert all(v in marks for v in f), f"fold {f}: every edge must be a query boundary"
        lo, hi, a, b = f
        m = sx.XGBRanker(**p).fit(Xf[lo:hi], yf[lo:hi], qid=q[lo:hi])
        assert sx.last_backend == "shira", "the ranking fit of a window ran on stock XGBoost"
        preds.append(np.asarray(m.predict(Xf[a:b]), dtype=np.float64))
    t = time.perf_counter() - t0
    assert len(preds) == len(folds)
    return {"pred": preds, "regrows": len(folds), "method": "refit", "t_regrow": t, "t_folds": 0.0, "t_solve": 0.0,
            "t_fold_ms": 0.0, "reason": ("rank:pairwise: every window is its own fit on SHIRA's ranking engine (stock's "
                                         "model for the window); its pairs are drawn anew every round, so stored shapes "
                                         "have no value pass")}


def _xgb_rank_shapes(Xf: np.ndarray, yf: np.ndarray, qid: object, lo: int, hi: int, p: dict,
                     th: int) -> tuple[np.ndarray, np.ndarray, float]:
    import os

    from shira_cpp import product_cpp

    from . import xgboost as sx

    saved = os.environ.get("SHIRA_XGB_CUTS")
    os.environ["SHIRA_XGB_CUTS"] = "stock"
    try:
        m = sx.XGBRanker(**p).fit(Xf[lo:hi], yf[lo:hi], qid=np.asarray(qid)[lo:hi])
    finally:
        if saved is None:
            os.environ.pop("SHIRA_XGB_CUTS", None)
        else:
            os.environ["SHIRA_XGB_CUTS"] = saved
    sm = m.get_booster().shira_model
    assert sm is not None, "the ranking shape fit ran on stock XGBoost (no SHIRA model)"
    ids, nl = product_cpp.leaf_ids(sm.codes(Xf, clamp=True), sm.trees.nodes, sm.trees.count, nthread=th)
    assert ids.shape == (nl.size, Xf.shape[0])
    return ids, nl, float(sm.base_margin)


def _xgb_rank_window(ids: np.ndarray, nl: np.ndarray, lo: int, hi: int, yf: np.ndarray, edges: np.ndarray, bm: float,
                     p: dict, eta: float, lam: float, mcw: float, mds: float, th: int) -> np.ndarray:
    from shira_cpp import product_cpp

    from . import xgboost as sx

    gp = (edges[(edges >= lo) & (edges <= hi)] - lo).astype(np.int64)
    assert gp[0] == 0 and gp[-1] == hi - lo and gp.size >= 2
    npair = p.get("lambdarank_num_pair_per_sample")
    topk = 32 if npair in (None, "", 4294967295, "4294967295") else int(npair)
    leaf, _ = product_cpp.xgb_rank_ndcg(np.ascontiguousarray(ids[:, lo:hi]), nl, yf[lo:hi], gp, bm, None, topk=topk,
                                        exp_gain=sx._flag(p, "ndcg_exp_gain", True),
                                        norm_by_diff=sx._flag(p, "lambdarank_score_normalization", True),
                                        normalization=sx._flag(p, "lambdarank_normalization", True), eta=eta,
                                        reg_lambda=lam, reg_alpha=float(p.get("reg_alpha", p.get("alpha", 0.0))),
                                        min_child_weight=mcw, max_delta_step=mds, nthread=th)
    return leaf


def _xgb_train_params(p: dict, th: int) -> tuple[dict, int]:
    q = {k: v for k, v in p.items() if k not in ("n_estimators", "n_jobs")}
    q["nthread"] = int(th)
    return q, int(p.get("n_estimators", 100))


def _xgb_custom_shapes(Xf: np.ndarray, yf: np.ndarray, lo: int, hi: int, p: dict, th: int,
                       obj: object) -> tuple[np.ndarray, np.ndarray, float]:
    from shira_cpp import product_cpp

    from . import xgboost as sx

    q, rounds = _xgb_train_params(p, th)
    b = sx.train(q, sx.DMatrix(Xf[lo:hi], label=yf[lo:hi], nthread=th), rounds, obj=obj)
    sm = getattr(b, "shira_model", None)
    assert sm is not None, "the custom-objective shape fit ran on stock XGBoost (no SHIRA model)"
    ids, nl = product_cpp.leaf_ids(sm.codes(Xf, clamp=True), sm.trees.nodes, sm.trees.count, nthread=th)
    assert ids.shape == (nl.size, Xf.shape[0])
    return ids, nl, float(sm.base_margin)


def _xgb_custom_window(ids: np.ndarray, nl: np.ndarray, lo: int, hi: int, Xf: np.ndarray, yf: np.ndarray, bm: float,
                       p: dict, th: int, obj: object) -> np.ndarray:
    from . import xgboost as sx

    q, _ = _xgb_train_params(p, th)
    dwin = sx.DMatrix(Xf[lo:hi], label=yf[lo:hi], nthread=th)
    return sx._custom_route_values(q, np.ascontiguousarray(ids[:, lo:hi]), nl, dwin, bm, obj)


def _xgb_same_call(family: str, p: dict, wf: np.ndarray | None) -> tuple[dict, str]:
    if family != "xgboost":
        return p, ""
    from . import xgboost as sx

    why = []
    q = sx._dart_plain_params(p, {})
    if q is not None:
        p = q
        why.append("booster dart with no drop possible: the gbtree call's trees")
    if p.get("tree_method") == "approx":
        same = (wf is None and float(p.get("subsample") or 1.0) == 1.0
                and str(p.get("objective") or "reg:squarederror") in sx.APPROX_HIST_OBJ)
        p = dict(p, tree_method="hist")
        why.append("tree_method approx with hessian 1 on every row: the hist call's trees" if same else
                   "tree_method approx with a hessian that varies: hist's fixed cut points ( "
                   "speed first, not stock's approx model)")
    return p, "; ".join(why)


def _xgb_spw(family: str, obj: str, p: dict, yf: np.ndarray, wf: np.ndarray | None) -> tuple[np.ndarray | None, float]:
    if family != "xgboost":
        return wf, 1.0
    from . import xgboost as sx

    s = sx._spw(p)
    if s == 1.0 or obj not in sx.SPW_OBJ:
        return wf, 1.0
    assert s > 0.0, "scale_pos_weight must be positive"
    return sx._spw_weights({"objective": obj, "scale_pos_weight": s}, yf, wf), float(s)


def _xgb_spw_base(obj: str, y: np.ndarray, w: np.ndarray | None, s: float, th: int) -> float:
    import json

    from . import _xgb_fit
    from . import xgboost as sx

    dz = sx._core.DMatrix(np.zeros((y.size, 1), dtype=np.float32), label=y, weight=w, nthread=th)
    bz = sx._STOCK["train"]({"objective": obj, "tree_method": "hist", "max_depth": 1, "nthread": th,
                             "scale_pos_weight": float(s)}, dz, 1)
    b = np.asarray(json.loads(json.loads(bz.save_config())["learner"]["learner_model_param"]["base_score"]),
                   dtype=np.float64).reshape(-1)
    assert b.size == 1 and np.isfinite(b).all()
    return float(_xgb_fit.engine_base_margin(obj, float(b[0])))


def _window_base(family: str, obj: str, y: np.ndarray, th: int, p: dict, w: np.ndarray | None = None) -> float:
    from . import _xgb_fit

    if _xgb_multi(family, p):
        return _xgb_fit.multi_intercept(np.ascontiguousarray(y, dtype=np.float32), w, int(p["num_class"]), th)
    if family == "xgboost":
        b = _xgb_fit.intercept(obj, y, w, th, float(p.get("huber_slope", 1.0)))
        return float(_xgb_fit.engine_base_margin(obj, float(b)))
    if family == "catboost":
        return _cat_start(p, y, w)
    if w is None:
        return float(np.float32(np.mean(y, dtype=np.float64)))
    tot = float(np.sum(w, dtype=np.float64))
    assert tot > 0.0, "the window's row weights sum to 0"
    return float(np.float32(np.dot(y.astype(np.float64), w.astype(np.float64)) / tot))


_CAT_LAST = {"backend": "", "why": ""}
_CAT_REFUSED = (
    ("loss_function", ("RMSE",), "boosted_walk takes CatBoost's RMSE only"),
    ("leaf_estimation_method", ("Newton",), "boosted_walk re-solves CatBoost's Newton leaves only"),
    ("leaf_estimation_iterations", (1,), "boosted_walk re-solves one Newton step per tree only"),
    ("boosting_type", ("Plain",), "Ordered boosting: its leaves come from ordered permutations (no fixed-shape rule)"),
    ("grow_policy", ("SymmetricTree",), "boosted_walk takes CatBoost's symmetric trees only"),
    ("model_shrink_rate", (0, 0.0), "model_shrink_rate > 0 rescales earlier trees every iteration"),
    ("langevin", (False,), "langevin adds noise to the leaf values"),
    ("posterior_sampling", (False,), "posterior_sampling adds noise to the leaf values"),
    ("nan_mode", ("Min", "Max"), "nan_mode Forbidden: the walk takes Min / Max"),
)
_CAT_NO = ("cat_features", "text_features", "embedding_features", "eval_set", "od_type", "od_wait",
           "early_stopping_rounds", "use_best_model", "baseline")


def _cat_norm(p: dict) -> dict:
    from . import _cat_fit

    pn, why = _cat_fit.normalize(p)
    assert why is None, f"CatBoost parameters: {why}"
    return pn


def _cat_leaf_rule(p: dict) -> tuple[str, float, float, float, float]:
    pn = _cat_norm(p)
    for key, ok, why in _CAT_REFUSED:
        assert key not in pn or pn[key] in ok, f"{why} (asked: {key}={pn[key]!r})"
    bad = [k for k in _CAT_NO if pn.get(k) is not None]
    assert not bad, f"boosted_walk refuses {bad}: categorical / text features, evaluation sets and early stopping"
    l2 = float(np.float32(pn.get("l2_leaf_reg", 3.0)))
    assert l2 > 0.0, "l2_leaf_reg = 0: a leaf with no rows in a later window would be 0 / 0"
    return "reg:squarederror", 0.0, l2, 0.0, 0.0


def _cat_lr(p: dict, n: int) -> float:
    from . import _cat_fit

    pn = _cat_norm(p)
    bfa = bool(pn.get("boost_from_average", _cat_fit.LOSSES["RMSE"][1]))
    lr, why = _cat_fit._learning_rate(pn, "RMSE", _cat_fit.LOSSES["RMSE"][2], bfa, int(n), False)
    assert why is None and lr > 0.0, f"learning rate: {why}"
    return float(np.float32(lr))


def _cat_start(p: dict, y: np.ndarray, w: np.ndarray | None) -> float:
    from . import _cat_fit

    if not bool(_cat_norm(p).get("boost_from_average", _cat_fit.LOSSES["RMSE"][1])):
        return 0.0
    return float(_cat_fit.cat_cpp.start_value(y, w, "RMSE"))


def _cat_params(p: dict) -> str:
    p.setdefault("allow_writing_files", False)
    p.setdefault("verbose", False)
    auto = "learning_rate" not in _cat_norm(p)
    return ("CatBoost: shapes by SHIRA's CatBoost drop-in on the regrow fold's rows (score function, random strength, "
            "bootstrap and borders shape the trees only); every window re-solves the leaf values by CatBoost's RMSE "
            "Newton rule on all its rows, from its own starting value" + (
                " with CatBoost's automatic learning rate for its row count" if auto else ""))


def _cat_shapes(Xf: np.ndarray, yf: np.ndarray, lo: int, hi: int, p: dict, th: int,
                w: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    import logging
    import warnings

    from shira_cpp import cat_walk_cpp

    from . import catboost as scb

    sw = {} if w is None else {"sample_weight": w[lo:hi]}
    rec: list = []
    hnd = logging.Handler()
    hnd.emit = lambda r: rec.append(r.getMessage())
    lg = logging.getLogger("shira.catboost")
    level = lg.level
    lg.addHandler(hnd)
    lg.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = scb.CatBoostRegressor(**p).fit(Xf[lo:hi], yf[lo:hi], **sw)
    finally:
        lg.removeHandler(hnd)
        lg.setLevel(level)
    why = "; ".join(rec) or "no reason logged"
    stock = scb.last_backend != "shira" or "grown by stock CatBoost" in why
    _CAT_LAST.update(backend="stock" if stock else "shira", why=why)
    nan = str(_cat_norm(p).get("nan_mode", "Min"))
    borders, high, sf, sc, depth = cat_walk_cpp.shapes(cat_walk_cpp.model_doc(m), Xf.shape[1], nan)
    ids, nl = cat_walk_cpp.leaf_ids(cat_walk_cpp.codes(Xf, borders, high, th), sf, sc, depth, th)
    assert ids.shape == (nl.size, Xf.shape[0]) and nl.size == m.tree_count_
    return ids, nl


def _xgb_multi(family: str, p: dict) -> bool:
    return family == "xgboost" and str(p.get("objective", "")).startswith("multi:")


def _xgb_multi_params(p: dict, th: int) -> tuple[dict, int]:
    q = dict(p)
    rounds = int(q.pop("n_estimators", q.pop("num_boost_round", 100)))
    nj = q.pop("n_jobs", None)
    q.setdefault("nthread", int(nj) if nj else th)
    assert int(q.get("num_class", 0)) >= 2 and rounds >= 1, "multi:* needs num_class >= 2"
    return q, rounds


def _xgb_multi_shapes(Xf: np.ndarray, yf: np.ndarray, lo: int, hi: int, p: dict, th: int,
                      w: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    import os

    from . import xgboost as sx

    q, rounds = _xgb_multi_params(p, th)
    ft, ec = q.pop("feature_types", None), bool(q.pop("enable_categorical", False))
    saved = os.environ.get("SHIRA_XGB_CUTS")
    os.environ["SHIRA_XGB_CUTS"] = "stock"
    try:
        b = sx.train(q, sx.DMatrix(Xf[lo:hi], yf[lo:hi], weight=None if w is None else w[lo:hi], nthread=int(q["nthread"]),
                                   feature_types=ft, enable_categorical=ec), rounds)
    finally:
        if saved is None:
            os.environ.pop("SHIRA_XGB_CUTS", None)
        else:
            os.environ["SHIRA_XGB_CUTS"] = saved
    sm = b.shira_model
    assert sm is not None and sm.num_class == int(q["num_class"]), "the shape fit ran on stock XGBoost (no SHIRA model)"
    ids, nl = sx._sm_leaf_ids(sm, Xf, th, clamp=False)
    assert ids.shape == (nl.size, Xf.shape[0]) and nl.size % sm.num_class == 0
    return ids, nl


def _xgb_multi_window(ids: np.ndarray, nl: np.ndarray, lo: int, hi: int, a: int, b: int, yf: np.ndarray,
                      bm: np.ndarray, p: dict, eta: float, lam: float, mcw: float, mds: float, w: np.ndarray | None,
                      th: int) -> tuple[np.ndarray, np.ndarray]:
    from shira_cpp import product_cpp

    K = int(bm.size)
    assert K >= 2 and nl.size % K == 0 and 0 <= lo < hi <= a < b <= ids.shape[1]
    win = np.ascontiguousarray(ids[:, lo:hi])
    alpha = float(p.get("reg_alpha", p.get("alpha", 0.0)))
    if alpha != 0.0:
        leaf, _ = product_cpp.product_softmax_reg(win, nl, K, yf[lo:hi], bm, eta=eta, reg_lambda=lam, reg_alpha=alpha,
                                                  min_child_weight=mcw, max_delta_step=mds, weight=w, nthread=th)
    else:
        leaf, _ = product_cpp.product_softmax(win, nl, K, yf[lo:hi], bm, eta=eta, reg_lambda=lam, min_child_weight=mcw,
                                              max_delta_step=mds, weight=w, nthread=th)
    m = np.repeat(np.asarray(bm, dtype=np.float32)[:, None], b - a, axis=1)
    for t in range(leaf.shape[0]):
        m[t % K] += leaf[t, ids[t, a:b]]
    e = np.exp(m - m.max(axis=0))
    return leaf, (e / e.sum(axis=0)).T


def _move_tables(ids, nl, yf, tab, win, lo, hi, th, pairs=True):
    from shira_cpp import product_cpp

    upd = product_cpp.pair_update if pairs else product_cpp.leaf_sums
    if tab is None or lo < win[0] or hi < win[1] or lo > win[1] or (lo - win[0]) + (hi - win[1]) > hi - lo:
        L = int(nl.sum())
        tab = product_cpp.pair_tables(nl) if pairs else (np.zeros(L), np.zeros(L))
        upd(ids, lo, hi, nl, yf[lo:hi], tab, 1.0, nthread=th)
        return tab
    upd(ids, win[1], hi, nl, yf[win[1]:hi], tab, 1.0, nthread=th)
    upd(ids, win[0], lo, nl, yf[win[0]:lo], tab, -1.0, nthread=th)
    return tab


def _walk_args(X, y, folds, regrow, params, nthread):
    import os

    p = dict(params or {})
    assert X.ndim == 2 and y.shape == (X.shape[0],) and len(folds) >= 1 and regrow >= 0
    for lo, hi, a, b in folds:
        assert 0 <= lo < hi <= a < b <= X.shape[0], (lo, hi, a, b)
    top = max(int(f[3]) for f in folds)
    Xf = np.ascontiguousarray(X[:top], dtype=np.float32)
    yf = np.ascontiguousarray(y[:top], dtype=np.float32)
    assert np.isfinite(yf).all(), "y has NaN / inf: the leaf sums would be NaN"
    return p, Xf, yf, int(nthread or p.get("n_jobs") or os.cpu_count() or 1)


def _walk_weights(sample_weight: object, n: int, method: str) -> tuple[np.ndarray | None, str]:
    if sample_weight is None:
        return None, ""
    wf = np.ascontiguousarray(sample_weight, dtype=np.float32)
    assert wf.shape == (n,) and bool(np.isfinite(wf).all()) and bool((wf >= 0).all()), "sample_weight: one finite weight >= 0 per row"
    assert method != "table", "row weights: the table route holds unweighted sums; use method='auto' or 'product'"
    return wf, "row weights: values by the product over the window's rows (no tables)"


def _lgb_linear_rows(X: np.ndarray, ids: np.ndarray, nl: np.ndarray, leaf: np.ndarray, const: np.ndarray,
                     coeff: np.ndarray, fptr: np.ndarray, feats: np.ndarray, base: float, th: int) -> np.ndarray:
    from shira_cpp import product_cpp

    assert ids.ndim == 2 and ids.shape[1] == X.shape[0], "one leaf per tree and row"
    return product_cpp.linear_rows(np.ascontiguousarray(ids), nl, X, fptr, feats, leaf, const, coeff, base, nthread=th)


def _walk_regions(Xw: np.ndarray, yw: np.ndarray, regions: int, sample: int, lam: float, th: int) -> tuple | None:
    from shira_cpp import product_cpp

    from . import _lgb_planes as lpl

    feats = product_cpp.plane_feats(Xw, th)
    if feats.size == 0 or feats.size > product_cpp.PLANE_MAX_FEATS:
        return None
    got = product_cpp.plane_regions(Xw, yw, feats, step=max(1, Xw.shape[0] // sample), max_regions=regions,
                                    min_gain=lpl.MIN_GAIN, min_rows=lpl.MIN_ROWS, linear_lambda=lam, nthread=th)
    return None if got is None else (feats, got[0], got[1])


def _plane_rows(Xb: np.ndarray, plane: tuple, coef: np.ndarray, mean: np.ndarray, th: int) -> np.ndarray:
    from shira_cpp import product_cpp

    feats, nodes, thr = plane
    out = product_cpp.plane_apply(Xb, feats, nodes, thr, coef, nthread=th)
    bad = ~np.isfinite(out)
    if bool(bad.any()):
        flat = np.zeros_like(coef)
        flat[:, -1] = mean
        x0 = np.ascontiguousarray(np.nan_to_num(Xb[bad], nan=0.0, posinf=np.inf, neginf=-np.inf))
        out[bad] = product_cpp.plane_apply(x0, feats, nodes, thr, flat, nthread=1)
    return out


def _lgb_linear_walk(Xf: np.ndarray, yf: np.ndarray, folds: list, p: dict, th: int, regrow: int) -> dict:
    import os
    import time
    import warnings

    from shira_cpp import product_cpp

    from . import _lgb_first_read as lfr
    from . import lightgbm as slg

    assert p.get("objective", "regression") in _LGB_L2, "boosted_walk takes LightGBM's squared error only"
    assert float(p.get("reg_alpha", p.get("lambda_l1", 0.0))) == 0.0, "L1 leaf shrinkage is not supported"
    eta = float(p.get("learning_rate", 0.1))
    lam = float(p.get("reg_lambda", p.get("lambda_l2", 0.0)))
    mcw = float(p.get("min_child_weight", p.get("min_sum_hessian_in_leaf", 1e-3)))
    llam = float(p.get("linear_lambda", 0.0))
    bfa = bool(p.get("boost_from_average", True))
    X32 = np.ascontiguousarray(Xf, dtype=np.float32)
    y32 = np.ascontiguousarray(yf, dtype=np.float32)
    from . import _lgb_planes as lpl
    from . import _machine as mach

    nf = int(X32.shape[1])
    has_cat = any(p.get(key) not in (None, "", "auto", [], ()) for key in ("categorical_feature", "cat_feature",
                                                                         "categorical_column", "cat_column"))
    p_regions = 0 if has_cat else min(lpl._switch("lgb_linear_planes", nf), product_cpp.PLANE_MAX_REGIONS)
    p_sample = max(1, lpl._switch("lgb_linear_planes_sample", nf))
    p_rows = int(mach.value("lgb_first_read_rows_linear", nf))
    plane, n_regions = None, 0
    preds, ids, nl, fptr, feats = [], None, None, None, None
    curv, c_lo, c_hi = None, 0, 0
    nmax = int(max(max(f[1], f[3]) for f in folds))
    assert 1 <= nmax <= Xf.shape[0], "a fold reaches past the rows"
    t_regrow = t_folds = 0.0
    regrows = 0
    for k, (lo, hi, a, b) in enumerate(folds):
        t0 = time.perf_counter()
        grow = ids is None or (regrow > 0 and k % regrow == 0)
        pfit = None
        if not grow and plane is not None:
            pfit = product_cpp.plane_fit(X32[lo:hi], y32[lo:hi], *plane, linear_lambda=llam, nthread=th)
            grow = pfit is None
        if grow:
            plane, pfit = None, None
            if p_regions > 0 and hi - lo > p_rows:
                plane = _walk_regions(X32[lo:hi], y32[lo:hi], p_regions, p_sample, llam, th)
            if plane is not None:
                pfit = product_cpp.plane_fit(X32[lo:hi], y32[lo:hi], *plane, linear_lambda=llam, nthread=th)
                plane = plane if pfit is not None else None
            n_regions = 0 if plane is None else int(plane[1].shape[0]) + 1
            held = os.environ.get("SHIRA_LGB_LINEAR_PLANES")
            os.environ["SHIRA_LGB_LINEAR_PLANES"] = "0"
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = slg.LGBMRegressor(**p).fit(Xf[lo:hi], y32[lo:hi] if pfit is None else pfit[3])
            finally:
                if held is None:
                    os.environ.pop("SHIRA_LGB_LINEAR_PLANES", None)
                else:
                    os.environ["SHIRA_LGB_LINEAR_PLANES"] = held
            ids, nl = _id_array(np.asarray(m.predict(Xf[:nmax], pred_leaf=True)).reshape(nmax, -1).astype(np.int64))
            fptr, feats = lfr._linear_lists(m.booster_.model_to_string(), int(nl.size), int(nl.max()))
            regrows += 1
            curv, c_lo, c_hi = product_cpp.linear_curv_new(nl, fptr), lo, lo
        rest = y32[lo:hi] if pfit is None else pfit[3]
        base = float(np.float32(np.mean(rest, dtype=np.float64))) if bfa else 0.0
        if curv is not None:
            if lo != c_lo or hi < c_hi:
                curv[:], c_lo, c_hi = 0.0, lo, lo
            product_cpp.linear_curv_add(curv, ids, c_hi, hi, nl, X32[:nmax], fptr, feats, nthread=th)
            c_hi = hi
        leaf, const, coeff, _ = product_cpp.linear_values(
            np.ascontiguousarray(ids[:, lo:hi]), nl, X32[lo:hi], fptr, feats, rest, base, "reg:squarederror",
            eta=eta, reg_lambda=lam, min_child_weight=mcw, linear_lambda=llam, nthread=th, curv=curv)
        out = _lgb_linear_rows(X32[a:b], ids[:, a:b], nl, leaf, const, coeff, fptr, feats, base, th)
        if pfit is not None:
            out = out + _plane_rows(X32[a:b], plane, pfit[0], pfit[1], th)
        preds.append(out)
        if grow:
            t_regrow += time.perf_counter() - t0
        else:
            t_folds += time.perf_counter() - t0
    steps = max(1, len(folds) - regrows)
    return {"pred": preds, "regrows": regrows, "method": "linear leaves", "t_regrow": t_regrow, "t_folds": t_folds,
            "t_solve": t_folds, "t_fold_ms": 1e3 * t_folds / steps,
            "planes": n_regions,
            "reason": "linear_tree: every window's leaf models solved on the window's rows (the fused pass)"
                      + (f"; region planes first ({n_regions} region{'s' if n_regions != 1 else ''} at the last shape fit, a "
                         f"plane per region on all the window's rows)" if n_regions else "")}


def _lgb_rf_walk(Xf: np.ndarray, yf: np.ndarray, folds: list, p: dict, th: int, regrow: int) -> dict:
    import time

    assert p.get("objective", "regression") in _LGB_L2, "boosted_walk takes LightGBM's squared error only"
    for key in ("reg_alpha", "lambda_l1", "path_smooth", "max_delta_step"):
        assert float(p.get(key, 0.0)) == 0.0, f"boosting rf in the walk: {key} is not supported"
    lam = float(p.get("reg_lambda", p.get("lambda_l2", 0.0)))
    bfa = bool(p.get("boost_from_average", True))
    preds, ids, nl, tab, win, off = [], None, None, None, (0, 0), None
    t_regrow = t_folds = 0.0
    regrows = 0
    for k, (lo, hi, a, b) in enumerate(folds):
        t0 = time.perf_counter()
        grow = ids is None or (regrow > 0 and k % regrow == 0)
        if grow:
            ids, nl = _grow_shapes(Xf, yf, lo, hi, p, th, "lightgbm", None)
            off, tab, regrows = np.concatenate([[0], np.cumsum(nl)]).astype(np.int64), None, regrows + 1
            flat = np.repeat(nl == 1, nl)
        tab = _move_tables(ids, nl, yf, tab, win, lo, hi, th, pairs=False)
        win = (lo, hi)
        n_leaf, s_leaf = tab
        init = float(np.mean(yf[lo:hi], dtype=np.float64)) if bfa else 0.0
        den = n_leaf + lam
        val = init + np.where(den > 0, (s_leaf - init * n_leaf) / np.maximum(den, 1e-300), 0.0)
        val[flat] = 0.0
        preds.append(val[off[:-1, None] + ids[:, a:b]].mean(axis=0))
        if grow:
            t_regrow += time.perf_counter() - t0
        else:
            t_folds += time.perf_counter() - t0
    steps = max(1, len(folds) - regrows)
    return {"pred": preds, "regrows": regrows, "method": "leaf sums", "t_regrow": t_regrow, "t_folds": t_folds,
            "t_solve": t_folds, "t_fold_ms": 1e3 * t_folds / steps,
            "reason": "boosting rf: every window's leaves by LightGBM's rf rule on the window's rows (no bag)"}


def boosted_walk(X: np.ndarray, y: np.ndarray, folds: list, params: dict | None = None, regrow: int = 26,
                 nthread: int | None = None, method: str = "auto", family: str = "xgboost",
                 sample_weight: object = None, qid: object = None, obj: object = None) -> dict:
    import time

    from shira_cpp import product_cpp

    assert family in BOOST_FAMILIES and method in ("auto", "product", "table"), (family, method)
    p, Xf, yf, th = _walk_args(X, y, folds, regrow, params, nthread)
    if family == "catboost" and nthread is None and int(p.get("thread_count", -1)) > 0:
        th = int(p["thread_count"])
    if family == "xgboost" and str(p.get("objective", "")) == "rank:pairwise":
        assert sample_weight is None and obj is None and method != "table", "rank:pairwise in the walk: no row weights, no obj"
        return _xgb_rank_refit_walk(Xf, yf, folds, p, qid, X.shape[0])
    wf, note = _walk_weights(sample_weight, X.shape[0], method)
    wf = None if wf is None else wf[:Xf.shape[0]]
    if family == "lightgbm" and bool(p.get("linear_tree", False)):
        assert wf is None and obj is None and qid is None and method != "table", \
            "linear_tree in the walk: no row weights, obj, qid or table route"
        return _lgb_linear_walk(Xf, yf, folds, p, th, regrow)
    if family == "lightgbm" and str(p.get("boosting_type", p.get("boosting", "gbdt"))) in ("rf", "random_forest"):
        assert wf is None and obj is None and qid is None and method != "table", \
            "boosting rf in the walk: no row weights, obj, qid or table route"
        return _lgb_rf_walk(Xf, yf, folds, p, th, regrow)
    p, same = _xgb_same_call(family, p, wf)
    if family == "xgboost" and p.get("booster") == "dart":
        assert obj is None and qid is None and method != "table", "dart with drops in the walk: no obj, qid or table route"
        return _xgb_dart_refit_walk(Xf, yf, folds, p, wf, th)
    reason = "; ".join(v for v in (_family_params(family, p), note, same) if v)
    oname, eta, lam, mcw, mds = _leaf_rule(family, p)
    multi = _xgb_multi(family, p)
    rank = _xgb_rank_groups(family, p, qid, folds, X.shape[0], wf)
    assert obj is None or (family == "xgboost" and callable(obj) and rank is None and not multi and wf is None
                           and method != "table"), "obj: a callable, family xgboost, one output, no row weights, not the table route"
    npt = int(p.get("num_parallel_tree", 1)) if family == "xgboost" else 1
    assert npt >= 1 and (npt == 1 or not multi), "num_parallel_tree with a multi-class objective: not in the walk yet"
    assert npt == 1 or method != "table", "num_parallel_tree: the table route rolls one tree a round; use 'auto' or 'product'"
    assert oname in product_cpp.OBJ or multi or rank is not None, f"objective {oname!r}"
    assert rank is None or method != "table", "rank:ndcg: the table route is squared error only"
    assert method != "table" or oname == "reg:squarederror", "the table route is squared error only"
    wv, spw = _xgb_spw(family, oname, p, yf, wf)
    assert method != "table" or spw == 1.0, "scale_pos_weight: the table route holds unweighted sums; use 'auto' or 'product'"
    if spw != 1.0:
        reason = "; ".join(v for v in (reason, f"scale_pos_weight {spw:g}: every window's values and intercept take "
                                               f"XGBoost's gradient weight on the rows labelled 1 (product route)") if v)
    assert method != "table" or family != "catboost", ("CatBoost: the pair solve stores float32 leaves (XGBoost's "
                                                       "storage), CatBoost's are float64; use method='auto' or 'product'")
    preds, ids, nl, tab, win, used = [], None, None, None, (0, 0), method
    lmono = _lgb_mono_signs(p, Xf.shape[1]) if family == "lightgbm" else None
    assert lmono is None or method != "table", "monotone constraints: the table route has no bounds; use 'auto' or 'product'"
    mtree = mcount = None
    rank_bm = 0.0
    t_regrow = t_folds = t_solve = 0.0
    regrows = 0
    for k, (lo, hi, a, b) in enumerate(folds):
        t0 = time.perf_counter()
        grow = ids is None or (regrow > 0 and k % regrow == 0)
        if grow:
            if obj is not None:
                ids, nl, rank_bm = _xgb_custom_shapes(Xf, yf, lo, hi, p, th, obj)
            elif rank is not None:
                ids, nl, rank_bm = _xgb_rank_shapes(Xf, yf, qid, lo, hi, p, th)
            else:
                ids, nl = _grow_shapes(Xf, yf, lo, hi, p, th, family, wf)
            if family == "catboost" and _CAT_LAST["backend"] != "shira":
                reason = "; ".join(v for v in (reason, f"fold {k}: the tree shapes came from stock CatBoost "
                                                       f"({_CAT_LAST['why']})") if v)
            used = method if method != "auto" else (
                "table" if wv is None and oname == "reg:squarederror" and int(nl.sum()) <= TABLE_MAX_LEAVES and npt == 1
                and family != "catboost" and obj is None and lmono is None else "product")
            tab, regrows = None, regrows + 1
            if lmono is not None:
                mtree, mcount = _lgb_mono_tree(_LGB_LAST["model"], lmono, nl)
        if rank is not None or obj is not None:
            bm = rank_bm
        elif spw != 1.0:
            bm = _xgb_spw_base(oname, yf[lo:hi], None if wf is None else wf[lo:hi], spw, th)
        else:
            bm = _window_base(family, oname, yf[lo:hi], th, p, None if wf is None else wf[lo:hi])
        if family == "catboost":
            eta = _cat_lr(p, hi - lo)
        if used == "table":
            tab = _move_tables(ids, nl, yf, tab, win, lo, hi, th)
            win = (lo, hi)
            t1 = time.perf_counter()
            leaf = product_cpp.pair_solve(tab, nl, bm, eta, lam, mcw, mds)
        else:
            t1 = time.perf_counter()
            if multi:
                leaf, prob = _xgb_multi_window(ids, nl, lo, hi, a, b, yf, bm, p, eta, lam, mcw, mds,
                                               None if wv is None else wv[lo:hi], th)
                preds.append(prob)
            elif family == "catboost":
                from shira_cpp import cat_walk_cpp

                leaf, _ = cat_walk_cpp.window(ids, lo, hi, nl, yf[lo:hi], bm, eta, lam,
                                              None if wf is None else wf[lo:hi], th)
                preds.append(cat_walk_cpp.rows(ids, a, b, leaf, bm, th))
            elif obj is not None:
                leaf = _xgb_custom_window(ids, nl, lo, hi, Xf, yf, bm, p, th, obj)
            elif rank is not None:
                leaf = _xgb_rank_window(ids, nl, lo, hi, yf, rank, bm, p, eta, lam, mcw, mds, th)
            elif lmono is not None:
                leaf, _ = product_cpp.product_bounded(np.ascontiguousarray(ids[:, lo:hi]), nl, mtree, mcount, yf[lo:hi], bm,
                                                      oname, eta=eta, reg_lambda=lam, min_child_weight=mcw,
                                                      weight=None if wv is None else wv[lo:hi], nthread=th)
            elif npt > 1:
                leaf, _ = product_cpp.product_parallel(np.ascontiguousarray(ids[:, lo:hi]), nl, yf[lo:hi], bm, oname, npt,
                                                       eta=float(np.float32(eta) / np.float32(npt)), reg_lambda=lam,
                                                       min_child_weight=mcw, max_delta_step=mds,
                                                       weight=None if wv is None else wv[lo:hi], nthread=th)
            else:
                leaf = product_cpp.product_window(ids, lo, hi, nl, yf[lo:hi], bm, oname, eta=eta, reg_lambda=lam,
                                                  min_child_weight=mcw, max_delta_step=mds,
                                                  weight=None if wv is None else wv[lo:hi], nthread=th)
        if family != "catboost" and not multi:
            preds.append(bm + leaf[np.arange(leaf.shape[0])[:, None], ids[:, a:b]].astype(np.float64).sum(axis=0))
        t2 = time.perf_counter()
        if grow:
            t_regrow += t2 - t0
        else:
            t_folds += t2 - t0
            t_solve += t2 - t1
    steps = max(1, len(folds) - regrows)
    return {"pred": preds, "regrows": regrows, "method": used, "t_regrow": t_regrow, "t_folds": t_folds, "t_solve": t_solve,
            "t_fold_ms": 1e3 * t_folds / steps, "reason": reason}


def forest_walk(X: np.ndarray, y: np.ndarray, folds: list, model: str = "random_forest", params: dict | None = None,
                regrow: int = 0, nthread: int | None = None) -> dict:
    import time

    assert model in FOREST_MODELS + SINGLE_TREE_MODELS, model
    p, Xf, yf, th = _walk_args(X, y, folds, regrow, params, nthread)
    msl = p.get("min_samples_leaf", 1)
    assert model in SINGLE_TREE_MODELS or (isinstance(msl, (int, np.integer)) and msl >= 20), \
        "forest_walk needs an integer min_samples_leaf >= 20 for a forest"
    assert p.get("criterion", "squared_error") == "squared_error", "forest_walk takes squared error only"
    if model in FOREST_MODELS:
        p.setdefault("n_jobs", th)
    preds, ids, nl, tab, win, off = [], None, None, None, (0, 0), None
    t_regrow = t_folds = 0.0
    regrows = 0
    for k, (lo, hi, a, b) in enumerate(folds):
        t0 = time.perf_counter()
        grow = ids is None or (regrow > 0 and k % regrow == 0)
        if grow:
            ids, nl = _grow_shapes(Xf, yf, lo, hi, p, th, model)
            off, tab, regrows = np.concatenate([[0], np.cumsum(nl)]).astype(np.int64), None, regrows + 1
        tab = _move_tables(ids, nl, yf, tab, win, lo, hi, th, pairs=False)
        win = (lo, hi)
        base = float(np.mean(yf[lo:hi], dtype=np.float64))
        n_leaf, s_leaf = tab
        val = np.where(n_leaf > 0, s_leaf / np.maximum(n_leaf, 1e-300), base)
        preds.append(val[off[:-1, None] + ids[:, a:b]].mean(axis=0))
        if grow:
            t_regrow += time.perf_counter() - t0
        else:
            t_folds += time.perf_counter() - t0
    steps = max(1, len(folds) - regrows)
    return {"pred": preds, "regrows": regrows, "t_regrow": t_regrow, "t_folds": t_folds, "t_fold_ms": 1e3 * t_folds / steps}


def _bagging_shapes(Xf: np.ndarray, yf: np.ndarray, lo: int, hi: int, p: dict,
                    classifier: bool = False) -> tuple[np.ndarray, np.ndarray]:
    import warnings

    from . import sklearn as ssk

    cls = ssk.BaggingClassifier if classifier else ssk.BaggingRegressor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = cls(**p).fit(Xf[lo:hi], yf[lo:hi])
    assert ssk.last_backend == "shira", "the shape fit ran on stock scikit-learn"
    cols = np.arange(Xf.shape[1])
    out = np.empty((Xf.shape[0], len(m.estimators_)), dtype=np.int64)
    for t, (est, f) in enumerate(zip(m.estimators_, m.estimators_features_)):
        xs = Xf if np.array_equal(np.asarray(f), cols) else np.ascontiguousarray(Xf[:, f])
        leaf = est.tree_.children_left == -1
        out[:, t] = np.where(leaf, np.cumsum(leaf) - 1, -1)[est.apply(xs)]
    return _id_array(out)


def bagging_walk(X: np.ndarray, y: np.ndarray, folds: list, params: dict | None = None, regrow: int = 0,
                 nthread: int | None = None, classifier: bool = False) -> dict:
    import time

    if classifier:
        return _bagging_class_walk(X, y, folds, params, regrow, nthread)
    p, Xf, yf, th = _walk_args(X, y, folds, regrow, params, nthread)
    preds, ids, nl, tab, win, off = [], None, None, None, (0, 0), None
    t_regrow = t_folds = 0.0
    regrows = 0
    for k, (lo, hi, a, b) in enumerate(folds):
        t0 = time.perf_counter()
        grow = ids is None or (regrow > 0 and k % regrow == 0)
        if grow:
            ids, nl = _bagging_shapes(Xf, yf, lo, hi, p)
            off, tab, regrows = np.concatenate([[0], np.cumsum(nl)]).astype(np.int64), None, regrows + 1
        tab = _move_tables(ids, nl, yf, tab, win, lo, hi, th, pairs=False)
        win = (lo, hi)
        base = float(np.mean(yf[lo:hi], dtype=np.float64))
        n_leaf, s_leaf = tab
        val = np.where(n_leaf > 0, s_leaf / np.maximum(n_leaf, 1e-300), base)
        preds.append(val[off[:-1, None] + ids[:, a:b]].mean(axis=0))
        if grow:
            t_regrow += time.perf_counter() - t0
        else:
            t_folds += time.perf_counter() - t0
    steps = max(1, len(folds) - regrows)
    return {"pred": preds, "regrows": regrows, "t_regrow": t_regrow, "t_folds": t_folds, "t_fold_ms": 1e3 * t_folds / steps}


ADA_LOSS = {"linear": 0, "square": 1, "exponential": 2}


def _ada_median(per_round: np.ndarray, weights: np.ndarray) -> np.ndarray:
    assert per_round.ndim == 2 and per_round.shape[0] == weights.shape[0] >= 1
    predictions = np.ascontiguousarray(per_round).T
    sorted_idx = np.argsort(predictions, axis=1)
    weight_cdf = np.cumsum(weights[sorted_idx], axis=1)
    median_or_above = weight_cdf >= 0.5 * weight_cdf[:, -1][:, np.newaxis]
    median_idx = median_or_above.argmax(axis=1)
    rows = np.arange(predictions.shape[0])
    return predictions[rows, sorted_idx[rows, median_idx]]


def _ada_shapes(Xf: np.ndarray, yf: np.ndarray, lo: int, hi: int, p: dict, th: int) -> tuple:
    import warnings

    from shira_cpp import node_stats_cpp

    from . import sklearn as ssk

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ssk.AdaBoostRegressor(**p).fit(Xf[lo:hi], yf[lo:hi])
    assert ssk.last_backend == "shira", "the shape fit ran on stock scikit-learn"
    ids, nl = node_stats_cpp.leaf_ids([e.tree_ for e in m.estimators_], Xf, th)
    return np.ascontiguousarray(ids), np.ascontiguousarray(nl, dtype=np.int32), float(m.learning_rate), ADA_LOSS[m.loss]


def adaboost_walk(X: np.ndarray, y: np.ndarray, folds: list, params: dict | None = None, regrow: int = 0,
                  nthread: int | None = None, classifier: bool = False) -> dict:
    import time

    if classifier:
        return _ada_walk_clf(X, y, folds, params, regrow, nthread)
    p, Xf, yf, th = _walk_args(X, y, folds, regrow, params, nthread)
    y64 = np.ascontiguousarray(yf, dtype=np.float64)
    preds, rounds, shapes, regrows, t_regrow, t_folds = [], [], None, 0, 0.0, 0.0
    for k, (lo, hi, a, b) in enumerate(folds):
        t0 = time.perf_counter()
        grow = shapes is None or (regrow > 0 and k % regrow == 0)
        if grow:
            shapes, regrows = _ada_shapes(Xf, yf, lo, hi, p, th), regrows + 1
        ids, nl, lr, loss = shapes
        T, nt = int(nl.size), b - a
        out, w, e, kept = np.empty((T, nt)), np.empty(T), np.empty(T), np.zeros(1, dtype=np.int32)
        check(_l().shira_ada_window(ids.ctypes.data, ids.itemsize, nl.ctypes.data, T, Xf.shape[0], y64.ctypes.data,
                                    lo, hi, a, b, lr, loss, out.ctypes.data, w.ctypes.data, e.ctypes.data,
                                    kept.ctypes.data), "shira_ada_window")
        r = int(kept[0])
        assert 1 <= r <= T
        preds.append(_ada_median(out[:r], w[:r]))
        rounds.append(r)
        t_regrow, t_folds = (t_regrow + time.perf_counter() - t0, t_folds) if grow else \
            (t_regrow, t_folds + time.perf_counter() - t0)
    return {"pred": preds, "rounds": rounds, "regrows": regrows, "t_regrow": t_regrow, "t_folds": t_folds}


def _ada_decision(codes: np.ndarray, weights: np.ndarray, K: int) -> np.ndarray:
    assert codes.ndim == 2 and K >= 2 and weights.shape[0] >= codes.shape[0] >= 1
    classes = np.arange(K)[:, np.newaxis]
    pred = sum(np.where((c == classes).T, w, -1 / (K - 1) * w) for c, w in zip(codes, weights))
    pred /= weights.sum()
    if K == 2:
        pred[:, 0] *= -1
        return pred.sum(axis=1)
    return pred


def _ada_shapes_clf(Xf: np.ndarray, yk: np.ndarray, lo: int, hi: int, p: dict, th: int) -> tuple:
    import warnings

    from shira_cpp import node_stats_cpp

    from . import sklearn as ssk

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ssk.AdaBoostClassifier(**p).fit(Xf[lo:hi], yk[lo:hi])
    assert ssk.last_backend == "shira", "the shape fit ran on stock scikit-learn"
    ids, nl = node_stats_cpp.leaf_ids([e.tree_ for e in m.estimators_], Xf, th)
    return np.ascontiguousarray(ids), np.ascontiguousarray(nl, dtype=np.int32), float(m.learning_rate), int(m.n_estimators)


def _ada_walk_clf(X: np.ndarray, y: np.ndarray, folds: list, params: dict | None, regrow: int,
                  nthread: int | None) -> dict:
    import time

    classes = np.unique(y)
    K = int(classes.size)
    assert K >= 2, "one class in y"
    p, Xf, yk, th = _walk_args(X, np.searchsorted(classes, y).astype(np.float32), folds, regrow, params, nthread)
    y64 = np.ascontiguousarray(yk, dtype=np.float64)
    preds, rounds, shapes, regrows, t0 = [], [], None, 0, time.perf_counter()
    for k, (lo, hi, a, b) in enumerate(folds):
        if shapes is None or (regrow > 0 and k % regrow == 0):
            shapes, regrows = _ada_shapes_clf(Xf, yk, lo, hi, p, th), regrows + 1
        ids, nl, lr, n_est = shapes
        T, nt = int(nl.size), b - a
        out, w, e, kept = np.empty((T, nt)), np.zeros(max(T, n_est)), np.empty(max(T, n_est)), np.zeros(1, np.int32)
        check(_l().shira_ada_window_clf(ids.ctypes.data, ids.itemsize, nl.ctypes.data, T, Xf.shape[0],
                                        y64.ctypes.data, K, lo, hi, a, b, lr, out.ctypes.data, w.ctypes.data,
                                        e.ctypes.data, kept.ctypes.data), "shira_ada_window_clf")
        r = int(kept[0])
        if r == 0:
            raise ValueError("BaseClassifier in AdaBoostClassifier ensemble is worse than random, ensemble can not be fit.")
        dec = _ada_decision(out[:r], w, K)
        preds.append(classes.take(dec > 0, axis=0) if K == 2 else classes.take(np.argmax(dec, axis=1), axis=0))
        rounds.append(r)
    return {"pred": preds, "classes": classes, "rounds": rounds, "regrows": regrows, "seconds": time.perf_counter() - t0}


def _bagging_class_walk(X: np.ndarray, y: np.ndarray, folds: list, params: dict | None, regrow: int,
                        nthread: int | None) -> dict:
    import time

    classes = np.unique(y)
    assert classes.size >= 2, "one class in y"
    p, Xf, yf, th = _walk_args(X, np.searchsorted(classes, y).astype(np.float32), folds, regrow, params, nthread)
    ind = [np.ascontiguousarray((yf == c).astype(np.float32)) for c in range(classes.size)]
    preds, proba, ids, nl, tabs, win, off, regrows = [], [], None, None, None, (0, 0), None, 0
    t0 = time.perf_counter()
    for k, (lo, hi, a, b) in enumerate(folds):
        if ids is None or (regrow > 0 and k % regrow == 0):
            ids, nl = _bagging_shapes(Xf, yf, lo, hi, p, classifier=True)
            off = np.concatenate([[0], np.cumsum(nl)]).astype(np.int64)
            tabs, win, regrows = [None] * classes.size, (0, 0), regrows + 1
        tabs = [_move_tables(ids, nl, v, t, win, lo, hi, th, pairs=False) for v, t in zip(ind, tabs)]
        win = (lo, hi)
        frac = _class_fractions(tabs, ind, lo, hi)
        pr = frac[off[:-1, None] + ids[:, a:b]].mean(axis=0)
        assert pr.shape == (b - a, classes.size)
        proba.append(pr)
        preds.append(classes.take(np.argmax(pr, axis=1)))
    return {"pred": preds, "proba": proba, "classes": classes, "regrows": regrows, "seconds": time.perf_counter() - t0}


def _class_fractions(tabs: list, ind: list, lo: int, hi: int) -> np.ndarray:
    n_leaf = tabs[0][0]
    base = np.array([float(np.mean(v[lo:hi], dtype=np.float64)) for v in ind])
    assert n_leaf.ndim == 1 and base.size == len(tabs)
    cols = [np.where(n_leaf > 0, t[1] / np.maximum(n_leaf, 1e-300), base[c]) for c, t in enumerate(tabs)]
    return np.stack(cols, axis=1)


def tree_classifier_walk(X: np.ndarray, y: np.ndarray, folds: list, model: str = "extra_tree_classifier",
                         params: dict | None = None, regrow: int = 0, nthread: int | None = None) -> dict:
    import time

    assert model in SINGLE_TREE_CLASSIFIERS, model
    classes = np.unique(y)
    assert classes.size >= 2, "one class in y"
    p, Xf, yf, th = _walk_args(X, np.searchsorted(classes, y).astype(np.float32), folds, regrow, params, nthread)
    ind = [np.ascontiguousarray((yf == c).astype(np.float32)) for c in range(classes.size)]
    proba, ids, nl, tabs, win, regrows = [], None, None, None, (0, 0), 0
    t0 = time.perf_counter()
    for k, (lo, hi, a, b) in enumerate(folds):
        if ids is None or (regrow > 0 and k % regrow == 0):
            ids, nl = _grow_shapes(Xf, yf, lo, hi, p, th, model)
            tabs, win, regrows = [None] * classes.size, (0, 0), regrows + 1
        tabs = [_move_tables(ids, nl, v, t, win, lo, hi, th, pairs=False) for v, t in zip(ind, tabs)]
        win = (lo, hi)
        proba.append(_class_fractions(tabs, ind, lo, hi)[ids[0, a:b]])
    return {"classes": classes, "proba": proba, "regrows": regrows, "seconds": time.perf_counter() - t0}


SVM_MODELS = {"linear_svc": "LinearSVC", "linear_svr": "LinearSVR", "svc": "SVC", "svr": "SVR", "nu_svc": "NuSVC",
              "nu_svr": "NuSVR", "one_class": "OneClassSVM"}


def svm_walk(X: np.ndarray, y: np.ndarray | None, folds: list, model: str = "linear_svc", params: dict | None = None,
             nthread: int | None = None) -> dict:
    import time
    from concurrent.futures import ThreadPoolExecutor

    from . import _threads
    from . import sklearn as ssk

    assert model in SVM_MODELS, model
    assert X.ndim == 2 and len(folds) >= 1 and (y is None) == (model == "one_class")
    for lo, hi, a, b in folds:
        assert 0 <= lo < hi <= a < b <= X.shape[0], (lo, hi, a, b)
    cls = getattr(ssk, SVM_MODELS[model])
    p = dict(params or {})
    budget = int(nthread or _threads.env_budget())
    workers = max(1, min(len(folds), budget))
    share = max(1, min(64, budget)) if workers == 1 else 1

    def one(fold: tuple) -> tuple:
        from . import _sk_dropin_svm as _svm

        lo, hi, a, b = fold
        est = cls(**p)
        with _svm.fit_threads(share):
            if y is None:
                est.fit(X[lo:hi])
            else:
                est.fit(X[lo:hi], y[lo:hi])
            return est.predict(X[a:b])

    seen = len(ssk.backend_history)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        got = list(pool.map(one, folds))
    sec = time.perf_counter() - t0
    back = list(ssk.backend_history[seen:])
    return {"pred": got, "on_shira": sum(1 for v in back if v == "shira"), "fits": len(back), "seconds": sec,
            "threads": workers}


CLUSTER_MODELS = {"kmeans": "KMeans", "agglomerative": "AgglomerativeClustering"}


def cluster_walk(X: np.ndarray, folds: list, model: str = "kmeans", params: dict | None = None,
                 nthread: int | None = None) -> dict:
    import time
    from concurrent.futures import ThreadPoolExecutor

    from . import _sk_dropin_cluster as _clu
    from . import _threads
    from . import sklearn as ssk

    assert model in CLUSTER_MODELS, model
    assert X.ndim == 2 and len(folds) >= 1
    for lo, hi, a, b in folds:
        assert 0 <= lo < hi <= a < b <= X.shape[0], (lo, hi, a, b)
    cls = getattr(ssk, CLUSTER_MODELS[model])
    p = dict(params or {})
    budget = int(nthread or _threads.env_budget())
    workers = max(1, min(len(folds), budget))
    share = max(1, min(64, budget)) if workers == 1 else 1

    def one(fold: tuple) -> np.ndarray:
        lo, hi, a, b = fold
        est = cls(**p)
        with _clu.fit_threads(share):
            est.fit(X[lo:hi])
            return est.predict(X[a:b]) if model == "kmeans" else est.labels_

    seen = len(ssk.backend_history)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        got = list(pool.map(one, folds))
    sec = time.perf_counter() - t0
    back = list(ssk.backend_history[seen:])
    return {"pred": got, "on_shira": sum(1 for v in back if v == "shira"), "fits": len(back), "seconds": sec,
            "threads": workers}


NEIGHBOR_MODELS = {"knn_classifier": "KNeighborsClassifier", "knn_regressor": "KNeighborsRegressor",
                   "nearest_neighbors": "NearestNeighbors"}


def _window_run(folds: list, nthread: int | None, one: Callable[[tuple, int], np.ndarray]) -> tuple[list, dict]:
    import time
    from concurrent.futures import ThreadPoolExecutor

    from . import _threads
    from . import sklearn as ssk

    budget = int(nthread or _threads.env_budget())
    workers = max(1, min(len(folds), budget // 4))
    cap = max(1, min(64, budget // workers))
    order = sorted(range(len(folds)), key=lambda i: -(folds[i][1] - folds[i][0]))
    from . import _sk_dropin_neighbors as _nbr

    seen = len(ssk.backend_history)
    rech0 = _nbr.FAST_TOTALS["rechecked"]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = dict(zip(order, pool.map(lambda i: one(folds[i], cap), order)))
    got = [done[i] for i in range(len(folds))]
    back = list(ssk.backend_history[seen:])
    return got, {"on_shira": sum(1 for v in back if v == "shira"), "fits": len(back),
                 "seconds": time.perf_counter() - t0, "threads": workers,
                 "rechecked": _nbr.FAST_TOTALS["rechecked"] - rech0}


def neighbors_walk(X: np.ndarray, y: np.ndarray | None, folds: list, model: str = "knn_classifier",
                   params: dict | None = None, nthread: int | None = None) -> dict:
    from . import _sk_dropin_neighbors as _nbr
    from . import sklearn as ssk

    assert model in NEIGHBOR_MODELS, model
    assert X.ndim == 2 and len(folds) >= 1 and (y is None) == (model == "nearest_neighbors")
    for lo, hi, a, b in folds:
        assert 0 <= lo < hi <= a < b <= X.shape[0], (lo, hi, a, b)
    cls, p = getattr(ssk, NEIGHBOR_MODELS[model]), dict(params or {})

    def one(fold: tuple, cap: int) -> np.ndarray:
        lo, hi, a, b = fold
        with _nbr.engine_threads(cap):
            est = cls(**p)
            if y is None:
                est.fit(X[lo:hi])
                return est.kneighbors(X[a:b], return_distance=False)
            est.fit(X[lo:hi], y[lo:hi])
            return est.predict(X[a:b])

    got, rec = _window_run(folds, nthread, one)
    return {"pred": got, **rec}


def dbscan_walk(X: np.ndarray, folds: list, params: dict | None = None, nthread: int | None = None) -> dict:
    from . import _sk_dropin_neighbors as _nbr
    from . import sklearn as ssk

    assert X.ndim == 2 and len(folds) >= 1
    for lo, hi, _a, _b in folds:
        assert 0 <= lo < hi <= X.shape[0], (lo, hi)
    p = dict(params or {})

    def one(fold: tuple, cap: int) -> np.ndarray:
        lo, hi = fold[0], fold[1]
        with _nbr.engine_threads(cap):
            return ssk.DBSCAN(**p).fit(X[lo:hi]).labels_

    got, rec = _window_run(folds, nthread, one)
    return {"pred": got, **rec}


DECOMP_MODELS = {"nmf": "NMF", "fastica": "FastICA"}


def decomp_walk(X: np.ndarray, folds: list, model: str = "nmf", params: dict | None = None,
                nthread: int | None = None) -> dict:
    from . import _sk_dropin_decomp as _dec
    from . import sklearn as ssk

    assert model in DECOMP_MODELS, model
    assert X.ndim == 2 and len(folds) >= 1
    for lo, hi, _a, _b in folds:
        assert 0 <= lo < hi <= X.shape[0], (lo, hi)
    cls, p = getattr(ssk, DECOMP_MODELS[model]), dict(params or {})

    def one(fold: tuple, cap: int) -> np.ndarray:
        with _dec.fit_threads(cap):
            return cls(**p).fit(X[fold[0]:fold[1]]).components_

    got, rec = _window_run(folds, nthread, one)
    return {"pred": got, **rec}


def nmf_walk(X: np.ndarray, folds: list, params: dict | None = None, nthread: int | None = None) -> dict:
    return decomp_walk(X, folds, "nmf", params, nthread)


def fastica_walk(X: np.ndarray, folds: list, params: dict | None = None, nthread: int | None = None) -> dict:
    return decomp_walk(X, folds, "fastica", params, nthread)


_I64 = ctypes.c_int64
_PREP_SIGS = {
    "shira_prep_ref": ([_P, _I32, _I64, _I64, _I64, _P], _INT),
    "shira_prep_block_totals": ([_P, _I32, _I64, _I64, _I64, _P, _I32, _P, _I32, _P, _P], _INT),
    "shira_prep_scaler_windows": ([_P, _I32, _I64, _P, _P, _I32, _I32, _P, _P, _P, _P, _P], _INT),
    "shira_prep_totals_len": ([_I64], _I64),
    "shira_prep_block_counts": ([_P, _P, _I64, _I64, _P, _I32, _P, _I32, _P], _INT),
    "shira_prep_window_order": ([_P, _I32, _I64, _I64, _I64, _P, _P, _I32, _P, _I32, _I32, _P, _P, _P, _P], _INT),
    "shira_prep_range_affine": ([_P, _I32, _I64, _I64, _I64, _P, _I32, _P, _P, _I32, _D, _D, _P, _I32, _P, _I64], _INT),
}
_PREP_DONE: list[bool] = []
PREP_BLOCK_ROWS = 65_536


def _p() -> ctypes.CDLL:
    h = lib()
    if not _PREP_DONE:
        for name, (args, res) in _PREP_SIGS.items():
            fn = getattr(h, name)
            fn.argtypes, fn.restype = args, res
        _PREP_DONE.append(True)
    return h


def _prep_matrix(X) -> np.ndarray:
    X = np.asarray(X)
    assert X.ndim == 2 and X.shape[0] >= 1 and X.shape[1] >= 1, "X must be a 2-D array"
    return np.ascontiguousarray(X, dtype=np.float32 if X.dtype == np.float32 else np.float64)


def prep_totals(X, starts, ref=None, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    X = _prep_matrix(X)
    n, p = X.shape
    st = np.ascontiguousarray(starts, dtype=np.int64)
    assert st.ndim == 1 and st.size >= 2 and st[0] >= 0 and st[-1] <= n and bool(np.all(np.diff(st) > 0)), "bad starts"
    kind = 1 if X.dtype == np.float32 else 0
    if ref is None:
        ref = np.empty(p)
        check(_p().shira_prep_ref(ptr(X), kind, n, p, X.strides[0], ptr(ref)), "shira_prep_ref")
    ref = f64(ref, (p,))
    out, flags = np.empty((st.size - 1, int(_p().shira_prep_totals_len(p)))), ctypes.c_int32(0)
    check(_p().shira_prep_block_totals(ptr(X), kind, n, p, X.strides[0], ptr(st), st.size - 1, ptr(ref), int(threads),
                                       ptr(out), ctypes.byref(flags)), "shira_prep_block_totals")
    if flags.value:
        raise ValueError(f"Input X contains infinity or a value too large for dtype('{X.dtype}').")
    return out, ref


def scaler_windows(blocks: np.ndarray, p: int, lo, hi, threads: int = 1) -> dict:
    lo, hi, nw = _win(lo, hi)
    b = f64(blocks)
    assert b.ndim == 2 and b.shape[1] == int(_p().shira_prep_totals_len(p))
    out = {k: np.empty((nw, p)) for k in ("count", "mean", "var", "min", "max")}
    check(_p().shira_prep_scaler_windows(ptr(b), b.shape[0], p, ptr(lo), ptr(hi), nw, int(threads),
                                         ptr(out["count"]), ptr(out["mean"]), ptr(out["var"]), ptr(out["min"]),
                                         ptr(out["max"])), "shira_prep_scaler_windows")
    return out


def prep_walk(X, folds: list, feature_range: tuple = (0.0, 1.0), nthread: int | None = None) -> dict:
    import time

    from sklearn.preprocessing._data import _handle_zeros_in_scale, _is_constant_feature

    from . import _threads

    t0 = time.perf_counter()
    X = _prep_matrix(X)
    n, p = X.shape
    lo = np.array([int(f[0]) for f in folds], dtype=np.int64)
    hi = np.array([int(f[1]) for f in folds], dtype=np.int64)
    assert lo.size >= 1 and bool(np.all(lo >= 0)) and bool(np.all(hi <= n)) and bool(np.all(hi > lo)), "bad folds"
    edges = np.unique(np.concatenate([lo, hi]))
    parts = [np.arange(a, b, PREP_BLOCK_ROWS, dtype=np.int64) for a, b in zip(edges[:-1], edges[1:])]
    starts = np.concatenate(parts + [edges[-1:]])
    th = int(nthread or _threads.env_budget())
    blocks, ref = prep_totals(X, starts, None, th)
    w = scaler_windows(blocks, p, np.searchsorted(starts, lo), np.searchsorted(starts, hi), th)
    count = w["count"].astype(np.int64)
    with np.errstate(invalid="ignore"):
        constant = _is_constant_feature(w["var"], w["mean"], count)
        scale = _handle_zeros_in_scale(np.sqrt(w["var"]), copy=False, constant_mask=constant)
    data_min, data_max = w["min"].astype(X.dtype), w["max"].astype(X.dtype)
    data_range = data_max - data_min
    mm_scale = (feature_range[1] - feature_range[0]) / _handle_zeros_in_scale(data_range, copy=True)
    max_abs = np.maximum(np.abs(data_min), np.abs(data_max))
    return {
        "n_observed": count, "n_rows": hi - lo,
        "standard": {"mean_": w["mean"], "var_": w["var"], "scale_": scale},
        "minmax": {"data_min_": data_min, "data_max_": data_max, "data_range_": data_range, "scale_": mm_scale,
                   "min_": feature_range[0] - data_min * mm_scale},
        "maxabs": {"max_abs_": max_abs, "scale_": _handle_zeros_in_scale(max_abs, copy=True)},
        "imputer_mean": {"statistics_": w["mean"]} if X.dtype == np.float64 else None,
        "seconds": time.perf_counter() - t0,
    }


def prep_range_transform(X, starts, shift, scale, clip: tuple | None = None, fill=None, threads: int = 1) -> np.ndarray:
    X = _prep_matrix(X)
    n, p = X.shape
    st = np.ascontiguousarray(starts, dtype=np.int64)
    assert st.ndim == 1 and st.size >= 2 and st[0] == 0 and st[-1] == n and bool(np.all(np.diff(st) > 0)), "bad starts"
    nr = st.size - 1
    shift, scale = f64(shift, (nr, p)), f64(scale, (nr, p))
    fl = None if fill is None else f64(fill, (nr, p))
    lo, hi = (float(clip[0]), float(clip[1])) if clip is not None else (0.0, 0.0)
    out = np.empty_like(X)
    check(_p().shira_prep_range_affine(ptr(X), 1 if X.dtype == np.float32 else 0, n, p, X.strides[0], ptr(st), nr,
                                       ptr(shift), ptr(scale), int(clip is not None), lo, hi, ptr(fl), int(threads),
                                       ptr(out), out.strides[0]), "shira_prep_range_affine")
    return out


def range_standardize(X, starts, clip: tuple | None = None, fill: float | None = None, nthread: int | None = None) -> dict:
    import time

    from sklearn.preprocessing._data import _handle_zeros_in_scale, _is_constant_feature

    from . import _threads

    t0 = time.perf_counter()
    X = _prep_matrix(X)
    n, p = X.shape
    st = np.ascontiguousarray(starts, dtype=np.int64)
    th = int(nthread or _threads.env_budget())
    blocks, _ = prep_totals(X, st, None, th)
    idx = np.arange(st.size - 1, dtype=np.int32)
    w = scaler_windows(blocks, p, idx, idx + 1, th)
    count = w["count"].astype(np.int64)
    with np.errstate(invalid="ignore"):
        constant = _is_constant_feature(w["var"], w["mean"], count)
        scale = _handle_zeros_in_scale(np.sqrt(w["var"]), copy=False, constant_mask=constant)
    fl = None if fill is None else np.full((st.size - 1, p), float(fill))
    out = prep_range_transform(X, st, w["mean"], scale, clip, fl, th)
    return {"out": out, "mean": w["mean"], "scale": scale, "n_observed": count, "seconds": time.perf_counter() - t0}


def encoder_walk(X, folds: list, nthread: int | None = None) -> dict:
    import time

    from . import _threads
    from . import sklearn as ss

    t0 = time.perf_counter()
    enc = ss.OrdinalEncoder().fit(X)
    codes, valid = enc._transform(X, handle_unknown="error", ensure_all_finite="allow-nan")
    codes = np.ascontiguousarray(codes, dtype=np.int64)
    valid = np.ascontiguousarray(valid, dtype=np.uint8)
    n, p = codes.shape
    cats = list(enc.categories_)
    lo = np.array([int(f[0]) for f in folds], dtype=np.int64)
    hi = np.array([int(f[1]) for f in folds], dtype=np.int64)
    assert lo.size >= 1 and bool(np.all(lo >= 0)) and bool(np.all(hi <= n)) and bool(np.all(hi > lo)), "bad folds"
    edges = np.unique(np.concatenate([lo, hi]))
    parts = [np.arange(a, b, PREP_BLOCK_ROWS, dtype=np.int64) for a, b in zip(edges[:-1], edges[1:])]
    starts = np.concatenate(parts + [edges[-1:]])
    koff = np.zeros(p + 1, dtype=np.int64)
    koff[1:] = np.cumsum([c.size for c in cats])
    th = int(nthread or _threads.env_budget())
    blocks = np.empty((starts.size - 1, int(koff[-1])), dtype=np.int64)
    check(_p().shira_prep_block_counts(ptr(codes), ptr(valid), n, p, ptr(starts), starts.size - 1, ptr(koff), th,
                                       ptr(blocks)), "shira_prep_block_counts")
    prefix = np.zeros((starts.size, int(koff[-1])), dtype=np.int64)
    np.cumsum(blocks, axis=0, out=prefix[1:])
    b_lo, b_hi = np.searchsorted(starts, lo), np.searchsorted(starts, hi)
    out: dict = {"categories": cats, "codes": codes, "present": [], "counts": [], "code_map": [], "most_frequent": []}
    for f in range(lo.size):
        tot = prefix[b_hi[f]] - prefix[b_lo[f]]
        pres, cnts, maps, mf = [], [], [], []
        for j in range(p):
            c = tot[koff[j]:koff[j + 1]]
            seen = c > 0
            pres.append(seen)
            cnts.append(c[seen])
            maps.append(np.where(seen, np.cumsum(seen) - 1, -1))
            cj = cats[j]
            real = seen.copy()
            if cj.size and cj.dtype.kind == "f" and np.isnan(cj[-1]):
                real[-1] = False
            if real.any():
                best = np.where(real, c, -1)
                mf.append(cj[int(np.argmax(best))])
            else:
                mf.append(None if cj.dtype == object else np.nan)
        out["present"].append(pres)
        out["counts"].append(cnts)
        out["code_map"].append(maps)
        out["most_frequent"].append(mf)
    out["seconds"] = time.perf_counter() - t0
    return out


def robust_walk(X, folds: list, quantile_range: tuple = (25.0, 75.0), unit_variance: bool = False,
                nthread: int | None = None) -> dict:
    import time

    from sklearn.preprocessing._data import _handle_zeros_in_scale

    from . import _threads

    t0 = time.perf_counter()
    X = _prep_matrix(X)
    n, p = X.shape
    q_min, q_max = float(quantile_range[0]), float(quantile_range[1])
    assert 0.0 <= q_min <= q_max <= 100.0, "bad quantile_range"
    lo = np.ascontiguousarray([int(f[0]) for f in folds], dtype=np.int64)
    hi = np.ascontiguousarray([int(f[1]) for f in folds], dtype=np.int64)
    assert lo.size >= 1 and bool(np.all(lo >= 0)) and bool(np.all(hi <= n)) and bool(np.all(hi > lo)), "bad folds"
    F = lo.size
    q = np.true_divide(np.array([50.0, q_min, q_max]), 100)
    count = np.empty((F, p), dtype=np.int64)
    v_lo, v_hi = np.empty((F, p, 3)), np.empty((F, p, 3))
    flags = ctypes.c_int32(0)
    th = int(nthread or _threads.env_budget())
    check(_p().shira_prep_window_order(ptr(X), 1 if X.dtype == np.float32 else 0, n, p, X.strides[0], ptr(lo), ptr(hi), F,
                                       ptr(q), 3, th, ptr(count), ptr(v_lo), ptr(v_hi), ctypes.byref(flags)),
          "shira_prep_window_order")
    if flags.value:
        raise ValueError(f"Input X contains infinity or a value too large for dtype('{X.dtype}').")
    dt = X.dtype
    seen = count > 0
    even = seen & (count % 2 == 0)
    a0, b0 = v_lo[:, :, 0].astype(dt), v_hi[:, :, 0].astype(dt)
    center = np.where(even, np.mean(np.stack([a0, b0]), axis=0, dtype=dt), a0).astype(dt, copy=False)
    center[~seen] = np.nan
    lerp = getattr(getattr(np.lib, "_function_base_impl", None), "_lerp", None)
    q_lo, q_hi = np.full((F, p), np.nan), np.full((F, p), np.nan)
    for k, dest in ((1, q_lo), (2, q_hi)):
        vi = (count - 1) * q[k]
        gamma = np.where(vi < count - 1, vi - np.floor(vi), 0.0)
        a, b = v_lo[:, :, k].astype(dt), v_hi[:, :, k].astype(dt)
        if lerp is not None:
            dest[seen] = np.asarray(lerp(a[seen], b[seen], gamma[seen]), dtype=np.float64)
            continue
        for f, j in zip(*np.nonzero(seen)):
            dest[f, j] = np.quantile(np.array([a[f, j], b[f, j]], dtype=dt), np.array([gamma[f, j]]))[0]
    scale = _handle_zeros_in_scale(q_hi - q_lo, copy=False)
    if unit_variance:
        from scipy import stats

        scale = scale / (stats.norm.ppf(q_max / 100.0) - stats.norm.ppf(q_min / 100.0))
    return {"n_observed": count, "robust": {"center_": center, "scale_": scale},
            "imputer_median": {"statistics_": center.copy()}, "seconds": time.perf_counter() - t0}


def gpr_walk(X: np.ndarray, y: np.ndarray, folds: list, params: dict | None = None) -> dict:
    import time

    from . import _sk_dropin_gpr as _g
    from . import _sk_dropin_kr as _k
    from . import sklearn as ssk

    assert X.ndim == 2 and len(folds) >= 1 and len(y) == X.shape[0]
    for lo, hi, a, b in folds:
        assert 0 <= lo < hi <= a < b <= X.shape[0], (lo, hi, a, b)
    p = dict(params or {})
    est = ssk.GaussianProcessRegressor(**p)
    sp = _g._kernel_spec(est)
    ends = [f[1] for f in folds]
    one_call = (not isinstance(sp, str) and all(f[0] == 0 for f in folds) and ends == sorted(ends)
                and np.ndim(y) == 1 and not est.normalize_y and np.ndim(est.alpha) == 0 and float(est.alpha) > 0.0
                and ends[-1] <= _k.TABLE_MAX_ROWS and not _g._exact_on())
    t0 = time.perf_counter()
    if not one_call:
        seen = len(ssk.backend_history)
        got = [ssk.GaussianProcessRegressor(**p).fit(X[lo:hi], y[lo:hi]).predict(X[a:b]) for lo, hi, a, b in folds]
        on = sum(1 for v in ssk.backend_history[seen:] if v == "shira")
        return {"pred": got, "on_shira": on, "fits": len(folds), "seconds": time.perf_counter() - t0,
                "threads": _k._threads(), "corrections": None}
    c, length, _ = sp
    gamma = 0.5 / (length * length)
    xx = np.ascontiguousarray(X[:ends[-1]], dtype=np.float64)
    out = _k.walk(xx, np.asarray(y[:ends[-1]], dtype=np.float64), ends, "rbf", float(est.alpha) / c, gamma,
                  landmarks=_g.PLAIN_FIRST, tol=_g.GPR_TOL)
    got = []
    for (lo, hi, a, b), dual in zip(folds, out["duals"]):
        xq = np.ascontiguousarray(X[a:b], dtype=np.float64)
        d2 = np.ascontiguousarray(dual.reshape(-1, 1))
        res = np.empty((xq.shape[0], 1))
        rc = _k._l().shira_kernel_predict_any(xx.ctypes.data, hi, xx.shape[1], d2.ctypes.data, 1, 0, gamma, 0.0, 0.0,
                                              xq.ctypes.data, xq.shape[0], _k._threads(), res.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"shira kernel predict: rc {rc}")
        got.append(res[:, 0])
    return {"pred": got, "on_shira": len(folds), "fits": len(folds), "seconds": time.perf_counter() - t0,
            "threads": _k._threads(), "corrections": out["iterations"].tolist()}


def kernel_ridge_walk(X, y, ends, kernel="rbf", alpha=1.0, gamma=None, degree=3, coef0=1, landmarks=500,
                      tol=1e-11, max_iter=2000, threads=0, kernel_params=None) -> dict:
    from ._sk_dropin_kr import walk
    return walk(X, y, ends, kernel, alpha, gamma, degree, coef0, landmarks, tol, max_iter, threads, kernel_params)
