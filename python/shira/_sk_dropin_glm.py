from __future__ import annotations

import threading
from typing import Any

import numpy as np
from scipy.optimize import OptimizeResult
from scipy.optimize._lbfgsb_py import status_messages, task_messages
from sklearn.utils.optimize import _check_optimize_result
from sklearn.utils.validation import _check_sample_weight, check_array, validate_data

NEWTON_MAX_P = 256
MAX_P = 512
_TLS = threading.local()


class Done(str):

    done = True


def _sparse(X: Any) -> bool:
    return hasattr(X, "tocsr") or hasattr(X, "tocsc")


def _x64(X: np.ndarray) -> np.ndarray:
    return X if X.dtype == np.float64 else np.ascontiguousarray(X, dtype=np.float64)


def _result(r: dict) -> OptimizeResult:
    msg = status_messages[r["task"][0]] + ": " + task_messages[r["task"][1]]
    return OptimizeResult(nit=r["nit"], status=r["status"], message=msg)


def _exact() -> bool:
    import os
    return os.environ.get("SHIRA_XGB_MODE", "").strip().lower() == "ordinary"


def _newton_loss(lid: int, power: float) -> int | None:
    if lid in (1, 2, 5):
        return lid
    if lid == 3:
        return 1 if power == 1.0 else 2 if power == 2.0 else 3 if 1.0 < power < 2.0 else None
    if lid == 4:
        return 5 if power == 0.0 else None
    return None


def _glm_inputs(est: Any, X: Any, y: Any, sample_weight: Any) -> tuple | str:
    from sklearn.linear_model._linear_loss import LinearModelLoss
    from . import glm

    if _sparse(X):
        return "sparse X"
    if est.solver != "lbfgs" and (_exact() or est.solver != "newton-cholesky"):
        return f"solver {est.solver!r} (lbfgs only)"
    if est.verbose:
        return "verbose output"
    try:
        est._validate_params()
        X, y = validate_data(est, X, y, accept_sparse=["csc", "csr"], dtype=[np.float64, np.float32],
                             y_numeric=True, multi_output=False)
        y = check_array(y, dtype=np.float64, order="C", ensure_2d=False)
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X, dtype=np.float64)
        base_loss = est._get_loss()
        if not base_loss.in_y_true_range(y):
            return "y outside the loss's range (stock raises)"
    except Exception as exc:
        return f"input check: {type(exc).__name__}"
    lid = glm.LOSS_IDS.get(type(base_loss).__name__)
    if lid is None:
        return f"loss {type(base_loss).__name__}"
    if not X.flags.c_contiguous or X.shape[1] > MAX_P or X.shape[0] < 1:
        return "X is not C-contiguous" if not X.flags.c_contiguous else f"more than {MAX_P} features"
    linear_loss = LinearModelLoss(base_loss=base_loss, fit_intercept=est.fit_intercept)
    if est.warm_start and hasattr(est, "coef_"):
        coef = np.concatenate((est.coef_, np.array([est.intercept_]))) if est.fit_intercept else est.coef_
        coef = coef.astype(np.float64, copy=False)
    else:
        coef = linear_loss.init_zero_coef(X, dtype=np.float64)
        if est.fit_intercept:
            coef[-1] = base_loss.link.link(np.average(y, weights=sample_weight))
    power = float(getattr(est, "power", 0.0)) if lid in (3, 4) else 0.0
    return X, y, sample_weight, base_loss, lid, power, coef


def fit_glm(est: Any, X: Any, y: Any, sample_weight: Any = None) -> str | None:
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    from . import glm

    got = _glm_inputs(est, X, y, sample_weight)
    if isinstance(got, str):
        return got
    X, y, sw, base_loss, lid, power, coef0 = got
    threads = getattr(_TLS, "row_threads", None) or _openmp_effective_n_threads()
    nl = _newton_loss(lid, power)
    if nl is not None and not _exact() and X.shape[1] <= NEWTON_MAX_P:
        r = glm.fit_glm_newton(_x64(X), y, sw, coef0, nl, power, alpha=est.alpha, fit_intercept=est.fit_intercept,
                               max_iter=max(est.max_iter, 1), threads=threads)
        if r is not None and np.isfinite(r["coef"]).all():
            est._base_loss = base_loss
            est.n_iter_ = r["steps"]
            coef = r["coef"]
            est.intercept_, est.coef_ = (coef[-1], coef[:-1]) if est.fit_intercept else (0.0, coef)
            return None
    if est.solver != "lbfgs":
        return f"solver {est.solver!r}: the Newton route declined (lbfgs replay only)"
    r = glm.fit_glm_lbfgs(_x64(X), y, sw, coef0, lid, power, alpha=est.alpha, fit_intercept=est.fit_intercept,
                          tol=est.tol, max_iter=est.max_iter,
                          threads=getattr(_TLS, "row_threads", None) or _openmp_effective_n_threads(),
                          x_was_f32=X.dtype == np.float32)
    if not np.isfinite(r["coef"]).all():
        return "engine: non-finite coefficients"
    est._base_loss = base_loss
    est._shira_xw = (r["xw_checks"], r["xw_mismatches"])
    est.n_iter_ = _check_optimize_result("lbfgs", _result(r), max_iter=est.max_iter)
    coef = r["coef"]
    if est.fit_intercept:
        est.intercept_, est.coef_ = coef[-1], coef[:-1]
    else:
        est.intercept_, est.coef_ = 0.0, coef
    return None


def fit_huber(est: Any, X: Any, y: Any, sample_weight: Any = None) -> str | None:
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    from . import glm

    if _sparse(X):
        return "sparse X"
    try:
        est._validate_params()
        X, y = validate_data(est, X, y, copy=False, accept_sparse=["csr"], y_numeric=True,
                             dtype=[np.float64, np.float32])
        sw = _check_sample_weight(sample_weight, X)
    except Exception as exc:
        return f"input check: {type(exc).__name__}"
    p = X.shape[1]
    if not X.flags.c_contiguous or p > MAX_P or sw.dtype != np.float64 or y.dtype.kind not in "fiu":
        return "X is not C-contiguous, more than 512 features, float32 sample_weight or non-numeric y"
    if est.warm_start and hasattr(est, "coef_"):
        if not est.fit_intercept:
            return "warm_start with fit_intercept=False"
        par0 = np.concatenate((est.coef_, [est.intercept_, est.scale_]))
    else:
        par0 = np.zeros(p + 2 if est.fit_intercept else p + 1)
        par0[-1] = 1
    threads = getattr(_TLS, "row_threads", None) or _openmp_effective_n_threads()
    if not _exact() and p <= NEWTON_MAX_P:
        xx, yy = _x64(X), np.asarray(y, dtype=np.float64)
        rn = glm.fit_huber_newton(xx, yy, sw, par0, epsilon=est.epsilon, alpha=est.alpha,
                                  fit_intercept=est.fit_intercept, max_iter=max(est.max_iter, 1), threads=threads)
        if rn is not None and np.isfinite(rn["par"]).all():
            par = rn["par"]
            est.n_iter_ = rn["steps"]
            est.scale_ = par[-1]
            est.intercept_ = par[-2] if est.fit_intercept else 0.0
            est.coef_ = par[:p]
            est.outliers_ = np.abs(yy - xx @ est.coef_ - est.intercept_) > est.scale_ * est.epsilon
            return None
    r = glm.fit_huber(_x64(X), np.asarray(y, dtype=np.float64), sw, par0, epsilon=est.epsilon, alpha=est.alpha,
                      fit_intercept=est.fit_intercept, tol=est.tol, max_iter=est.max_iter,
                      threads=getattr(_TLS, "row_threads", None) or _openmp_effective_n_threads())
    res = _result(r)
    if res.status == 2:
        raise ValueError("HuberRegressor convergence failed: l-BFGS-b solver terminated with %s" % res.message)
    par = r["par"]
    est.n_iter_ = _check_optimize_result("lbfgs", res, est.max_iter)
    est.scale_ = par[-1]
    est.intercept_ = par[-2] if est.fit_intercept else 0.0
    est.coef_ = par[:p]
    est.outliers_ = r["outliers"]
    est._shira_xw = (r["xw_checks"], r["xw_mismatches"])
    return None


_SGD_LOSS = {"CyHalfSquaredError": 1, "CyHuberLoss": 2, "EpsilonInsensitive": 3, "SquaredEpsilonInsensitive": 4,
             "Hinge": 5, "SquaredHinge": 6, "ModifiedHuber": 7, "CyHalfBinomialLoss": 8}
_SGD_LOCK = threading.Lock()
_SGD_STATE: dict = {"depth": 0, "saved": None, "data": {}, "last": None}


def _sgd_rec() -> dict:
    return getattr(_TLS, "sgd", None) or _SGD_STATE["last"]


def _sgd_make_dataset(X: Any, y: Any, sample_weight: Any, random_state: Any = None) -> tuple:
    stock = _SGD_STATE["saved"][1]
    ds, decay = stock(X, y, sample_weight, random_state=random_state)
    if not _sparse(X):
        _SGD_STATE["data"][id(ds)] = (np.ascontiguousarray(X), y, sample_weight)
    return ds, decay


def _sgd_refuse(args: tuple, kw: dict) -> str | None:
    loss, dataset, verbose, lr, one_class = args[4], args[8], args[16], args[21], args[24]
    if id(dataset) not in _SGD_STATE["data"]:
        return "sparse X"
    if verbose:
        return "verbose output"
    if one_class or lr not in (1, 2, 3, 4):
        return "one-class or passive-aggressive learning rate"
    if type(loss).__name__ not in _SGD_LOSS:
        return f"loss {type(loss).__name__}"
    return None


def _sgd_plain(*args: Any, **kw: Any) -> tuple:
    from . import glm

    assert len(args) >= 25
    (weights, intercept, avg_w, avg_icpt, loss, penalty, alpha, l1_ratio, dataset, vmask, early, cb, n_no_change,
     max_iter, tol, fit_icpt, _verbose, shuffle, seed, w_pos, w_neg, lr, eta0, power_t, _one) = args[:25]
    rest = dict(zip(("t", "intercept_decay", "average"), args[25:]))
    rest.update(kw)
    why = _sgd_refuse(args, kw)
    if why:
        _sgd_rec()["why"].append(why)
        _SGD_STATE["data"].pop(id(dataset), None)
        return _SGD_STATE["saved"][0](weights.dtype)(*args, **kw)
    X, y, sw = _SGD_STATE["data"].pop(id(dataset))
    red = loss.__reduce__()[1]
    ip = [_SGD_LOSS[type(loss).__name__], penalty, lr, int(bool(early)), n_no_change, max_iter, fit_icpt,
          int(bool(shuffle)), seed, int(rest.get("average", 0))]
    dp = [float(red[0]) if red else 0.0, alpha, l1_ratio, tol, w_pos, w_neg, eta0, power_t, rest.get("t", 1.0),
          rest.get("intercept_decay", 1.0)]
    score = (lambda icpt: float(cb(weights, icpt))) if early else None
    keep = (weights.copy(), None if avg_w is None else avg_w.copy())
    rc, icpt, aicpt, n_iter = glm.sgd_plain(X, y, sw, weights, avg_w, ip, dp, vmask, score, float(intercept),
                                            float(avg_icpt))
    if rc == 2:
        weights[:] = keep[0]
        if avg_w is not None:
            avg_w[:] = keep[1]
        _sgd_rec()["why"].append("weights near overflow")
        return _SGD_STATE["saved"][0](weights.dtype)(*args, **kw)
    if rc == 1:
        raise ValueError(("Floating-point under-/overflow occurred at epoch #%d. Scaling input data with "
                          "StandardScaler or MinMaxScaler might help.") % n_iter)
    _sgd_rec()["ran"] += 1
    return weights, icpt, avg_w, aicpt, n_iter


def _sgd_enter() -> dict:
    import sklearn.linear_model._stochastic_gradient as sg

    rec = {"why": [], "ran": 0}
    with _SGD_LOCK:
        if _SGD_STATE["depth"] == 0:
            _SGD_STATE["saved"] = (sg._get_plain_sgd_function, sg.make_dataset)
            sg._get_plain_sgd_function = lambda input_dtype: _sgd_plain
            sg.make_dataset = _sgd_make_dataset
        _SGD_STATE["depth"] += 1
        _SGD_STATE["last"] = rec
    _TLS.sgd = rec
    return rec


def _sgd_exit() -> None:
    import sklearn.linear_model._stochastic_gradient as sg

    _TLS.sgd = None
    with _SGD_LOCK:
        _SGD_STATE["depth"] -= 1
        if _SGD_STATE["depth"] == 0:
            sg._get_plain_sgd_function, sg.make_dataset = _SGD_STATE["saved"]
            _SGD_STATE["data"].clear()


def _sgd_exact(est: Any, X: Any, y: Any, args: tuple, kwargs: dict) -> str | None:
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    from . import glm

    if type(est).__name__ != "SGDRegressor" or est.loss != "squared_error":
        return "loss other than squared_error"
    if args or set(kwargs) - {"sample_weight"} or est.average or est.early_stopping:
        return "coef_init / intercept_init, average or early_stopping"
    if est.warm_start and hasattr(est, "coef_"):
        return "warm_start refit"
    try:
        X, y = validate_data(est, X, y, accept_sparse=False, copy=False, order="C", dtype=[np.float64, np.float32])
        sw = _check_sample_weight(kwargs.get("sample_weight"), X, dtype=np.float64)
    except Exception as exc:
        return f"input check: {type(exc).__name__}"
    n = X.shape[0]
    rho = {"l2": 0.0, "l1": 1.0, "elasticnet": float(est.l1_ratio), None: 0.0}[est.penalty]
    alpha = 0.0 if est.penalty is None else float(est.alpha)
    if rho == 0.0:
        x64, y64 = _x64(X), np.asarray(y, dtype=np.float64)
        s_sum = float(sw.sum())
        coef0 = np.zeros(X.shape[1] + int(bool(est.fit_intercept)))
        if est.fit_intercept:
            coef0[-1] = float(np.average(y64, weights=sw))
        r = glm.fit_glm_newton(x64, y64, None if np.all(sw == 1.0) else sw, coef0, 5, 0.0, alpha=alpha * n / s_sum,
                               fit_intercept=est.fit_intercept, max_iter=50,
                               threads=getattr(_TLS, "row_threads", None) or _openmp_effective_n_threads())
        if r is None or not np.isfinite(r["coef"]).all():
            return "the exact solve declined"
        c = r["coef"]
        coef, icpt, steps = (c[:-1], c[-1], max(r["steps"], 1)) if est.fit_intercept else (c, 0.0, max(r["steps"], 1))
    else:
        from . import sklearn as ssk
        m = ssk.ElasticNet(alpha=alpha, l1_ratio=rho, fit_intercept=est.fit_intercept, tol=1e-12, max_iter=100000)
        m.fit(X, y, sample_weight=None if np.all(sw == 1.0) else sw)
        coef, icpt, steps = np.asarray(m.coef_, dtype=np.float64), float(np.ravel(m.intercept_)[0]), int(m.n_iter_)
    est.coef_ = np.ascontiguousarray(coef, dtype=np.float64)
    est.intercept_ = np.array([icpt], dtype=np.float64)
    est.n_iter_ = steps
    est.t_ = 1.0 + steps * n
    return None


def fit_sgd(est: Any, X: Any, y: Any, *args: Any, **kwargs: Any) -> str | None:
    if _sparse(X):
        return "sparse X"
    if not _exact() and _sgd_exact(est, X, y, args, kwargs) is None:
        return None
    base = type(est)._shira_base
    rec = _sgd_enter()
    try:
        base.fit(est, X, y, *args, **kwargs)
    finally:
        _sgd_exit()
    if rec["why"] or not rec["ran"]:
        return Done(rec["why"][0] if rec["why"] else "no epoch loop ran")
    return None


def fit_folds(estimator: Any, X: Any, y: Any, folds: Any, sample_weight: Any = None, threads: int = 6) -> list:
    from concurrent.futures import ThreadPoolExecutor

    from sklearn.base import clone

    from . import glm

    glm._l()
    folds = [(int(lo), int(hi)) for lo, hi in folds]
    assert folds and threads >= 1 and hasattr(type(estimator), "_shira_base"), "a shira.sklearn estimator"
    fn = ROUTES["sklearn.linear_model"][type(estimator).__name__]
    base = type(estimator)._shira_base

    def one(k: int) -> Any:
        lo, hi = folds[k]
        est = clone(estimator)
        _TLS.row_threads = 1
        kw = {} if sample_weight is None else {"sample_weight": sample_weight[lo:hi]}
        try:
            why = fn(est, X[lo:hi], y[lo:hi], **kw)
        except (RuntimeError, AssertionError) as exc:
            why = f"engine: {exc}"
        finally:
            _TLS.row_threads = None
        if why and not getattr(why, "done", False):
            base.fit(est, X[lo:hi], y[lo:hi], **kw)
        est.shira_backend_ = "sklearn" if why else "shira"
        est.shira_reason_ = str(why) if why else None
        return est

    with ThreadPoolExecutor(max_workers=min(threads, len(folds))) as pool:
        return list(pool.map(one, range(len(folds))))


QUANTILE_DENSE_MAX = 1 << 26


def fit_quantile(est: Any, X: Any, y: Any, sample_weight: Any = None) -> str | None:
    from scipy import sparse
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    from . import glm

    if _exact():
        return "HiGHS (scipy.optimize.linprog) decides the result bit for bit; the stock fit is the exact route"
    try:
        est._validate_params()
        X, y = validate_data(est, X, y, accept_sparse=["csc", "csr", "coo"], y_numeric=True, multi_output=False)
        sw = _check_sample_weight(sample_weight, X)
    except Exception as exc:
        return f"input check: {type(exc).__name__}"
    if est.solver not in ("highs", "highs-ds", "highs-ipm"):
        return f"solver {est.solver!r} (the highs family only)"
    if est.solver_options is not None:
        return "solver_options (HiGHS's own settings)"
    if (sw < 0).any():
        return "a negative sample_weight"
    if sparse.issparse(X):
        if X.shape[0] * X.shape[1] > QUANTILE_DENSE_MAX:
            return f"sparse X above {QUANTILE_DENSE_MAX} cells"
        X = X.toarray()
    idx = np.nonzero(sw)[0]
    if idx.size < sw.size:
        X, y, sw = X[idx], np.asarray(y)[idx], sw[idx]
    r = glm.fit_quantile_ipm(np.ascontiguousarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64),
                             None if np.all(sw == 1.0) else sw, est.quantile, est.alpha, est.fit_intercept,
                             threads=getattr(_TLS, "row_threads", None) or _openmp_effective_n_threads())
    if r is None or not np.isfinite(r["coef"]).all():
        return "engine: the interior-point solve declined"
    est.n_iter_ = r["iterations"]
    est.coef_ = r["coef"]
    est.intercept_ = r["intercept"] if est.fit_intercept else 0.0
    return None


ROUTES = {"sklearn.linear_model": {"PoissonRegressor": fit_glm, "GammaRegressor": fit_glm,
                                   "QuantileRegressor": fit_quantile,
                                   "TweedieRegressor": fit_glm, "HuberRegressor": fit_huber,
                                   "SGDRegressor": fit_sgd, "SGDClassifier": fit_sgd}}
