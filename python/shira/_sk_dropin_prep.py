from __future__ import annotations

import ctypes
import functools
import importlib
from typing import Any, Callable

import numpy as np
from sklearn import config_context, get_config
from sklearn.utils.validation import FLOAT_DTYPES, check_array, check_is_fitted, validate_data

from . import _lib

_P, _I32, _I64, _D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_MAT = [_P, _I32, _I64, _I64, _I64, _I64]
_SIGS = {
    "shira_prep_std_fit": _MAT + [_I32, _P, _P, _P, _I32, _P, _P, _P, _P, _P],
    "shira_prep_std_fit_sums": _MAT + [_I32, _P, _P, _P, _I32, _P, _P, _P, _P, _P],
    "shira_prep_std_fit_weighted": _MAT + [_I32, _P, _P, _I32, _P, _P, _P, _P, _P, _P, _P, _P],
    "shira_prep_gemv": [_P, _I32, _I32, _I64, _I64, _P, _P, _P],
    "shira_prep_minmax_fit": _MAT + [_I32, _P, _P, _D, _D, _I32, _P, _P, _P, _P, _P, _P],
    "shira_prep_affine": _MAT + [_I32, _P, _I32, _P, _I32, _D, _D, _I32, _P, _I32, _P],
    "shira_prep_affine_inplace": _MAT + [_I32, _P, _I32, _P, _I32, _D, _D, _I32, _P],
    "shira_prep_impute_inplace": _MAT + [_I32, _D, _P, _I32, _P],
}
_SIGS.update({
    "shira_prep_robust_fit": _MAT + [_I32, _I32, _D, _D, _D, _I32, _P, _P, _P],
    "shira_prep_impute_fit": _MAT + [_I32, _I32, _D, _I32, _P, _P, _P],
    "shira_prep_impute_transform": _MAT + [_I32, _D, _P, _P, _I64, _P, _I64, _I32, _P, _I32, _P],
})
_SIGS.update({
    "shira_prep_robust_fit_tq": _SIGS["shira_prep_robust_fit"],
    "shira_prep_impute_fit_tq": _SIGS["shira_prep_impute_fit"],
})
_FLAG_WHY = {1: "an infinite value or an overflowed sum",
             4: "+0.0 and -0.0 in one column where numpy's sign is platform-defined",
             8: "NaN where missing_values is a value", 16: "a value that is not a str"}
_EMPTY, _WARN_MEAN, _WARN_VAR = 2, 32, 64
_SITES = {
    "std_mean": ("sklearn.utils.extmath", "updated_mean = (last_sum + new_sum) / updated_sample_count"),
    "std_t": ("sklearn.utils.extmath", "T = new_sum / new_sample_count"),
    "std_corr": ("sklearn.utils.extmath", "new_unnormalized_variance -= correction**2 / new_sample_count"),
    "nanmin": ("sklearn.utils._array_api", "return xp.asarray(numpy.nanmin(X, axis=axis))"),
    "nanmax": ("sklearn.utils._array_api", "return xp.asarray(numpy.nanmax(X, axis=axis))"),
    "std_sqrt": ("sklearn.preprocessing._data", "xp.sqrt(self.var_), copy=False, constant_mask=constant_mask"),
}
_SITE_AFTER: dict[str, str] = {}
_SITES.update({
    "median_small": ("sklearn.preprocessing._data", "self.center_ = np.nanmedian(X, axis=0)"),
    "median": ("numpy.lib._nanfunctions_impl", "return fnb._ureduce(a, func=_nanmedian, keepdims=keepdims,"),
    "percentile": ("numpy.lib._nanfunctions_impl", "return _nanquantile_unchecked("),
    "imputer_skip": ("sklearn.impute._base", "warnings.warn("),
})
_SITE_AFTER.update({"percentile": "def nanpercentile(",
                    "imputer_skip": "invalid_features = self.feature_names_in_[invalid_features]"})
_site_cache: dict = {}
WHY_STOCK = "not routed to SHIRA in this round"
_ready: list = []


def _h() -> ctypes.CDLL:
    handle = _lib.lib()
    if not _ready:
        for name, args in _SIGS.items():
            fn = getattr(handle, name)
            fn.argtypes, fn.restype = args, ctypes.c_int
        _ready.append(True)
    return handle


def _tq_on(X: np.ndarray) -> bool:
    import os

    from . import _machine

    v = os.environ.get("SHIRA_PREP_TQ", "").strip()
    if v in ("0", "1"):
        return v == "1"
    assert X.ndim == 2
    return X.dtype == np.float64 and X.shape[0] >= _machine.value("prep_tq_rows", max(1, int(X.shape[1])))


def _threads() -> int:
    from . import _sk_dropin_hgb as hg

    return hg.n_threads()


def prep_mode() -> str:
    import os

    return os.environ.get("SHIRA_PREP_MODE", "").strip().lower()


def _std_sums(features: int) -> bool:
    import os

    from . import _machine

    if prep_mode() == "ordinary":
        return False
    env = os.environ.get("SHIRA_PREP_STD_SUMS", "").strip()
    if env in ("0", "1"):
        return env == "1"
    return bool(_machine.value("prep_std_kept_sums", max(1, int(features))))


def _why_flags(rc: int, flags: int) -> str | None:
    if rc != 0:
        return f"engine rc={rc}"
    if flags & (1 | 4 | 8 | 16):
        return "; ".join(v for k, v in _FLAG_WHY.items() if flags & k)
    return None


def _site(name: str) -> tuple | None:
    if name not in _site_cache:
        import linecache

        mod = importlib.import_module(_SITES[name][0])
        lines = linecache.getlines(mod.__file__)
        start = 0
        if name in _SITE_AFTER:
            start = next((i for i, ln in enumerate(lines) if _SITE_AFTER[name] in ln), len(lines))
        hit = next((i for i in range(start, len(lines)) if lines[i].strip().startswith(_SITES[name][1])), None)
        _site_cache[name] = None if hit is None else (mod, hit + 1)
    return _site_cache[name]


def _sites_ok(names: tuple) -> bool:
    return all(_site(n) is not None for n in names)


def _warn_as_stock(name: str, message: str, category: Any = RuntimeWarning, times: int = 1) -> None:
    import warnings

    mod, lineno = _site(name)
    registry = mod.__dict__.setdefault("__warningregistry__", {})
    for _ in range(times):
        warnings.warn_explicit(message, category, filename=mod.__file__, lineno=lineno, module=mod.__name__,
                               registry=registry, module_globals=mod.__dict__)


def _is_sp(X: Any) -> bool:
    return hasattr(X, "tocsr") and hasattr(X, "format")


def _sp() -> Any:
    from . import _sk_prep_sparse

    return _sk_prep_sparse


def _container_why(X: Any) -> str | None:
    if hasattr(X, "tocsr") or hasattr(X, "tocsc"):
        return "sparse X"
    if get_config()["array_api_dispatch"]:
        return "array_api_dispatch"
    if isinstance(X, (np.ndarray, list, tuple)) or (hasattr(X, "iloc") and hasattr(X, "columns")):
        return None
    return f"input type {type(X).__name__}"


def _mat(X: np.ndarray) -> tuple | str:
    if X.dtype == np.float64:
        kind = 0
    elif X.dtype == np.float32:
        kind = 1
    else:
        return f"dtype {X.dtype}"
    n, p = X.shape
    if n == 0 or p == 0 or not X.flags.aligned:
        return "empty or unaligned array"
    s0 = X.strides[0] if n > 1 else X.itemsize * p
    s1 = X.strides[1] if p > 1 else X.itemsize
    if s0 <= 0 or s1 <= 0:
        return "array with a zero or negative stride"
    return (X.ctypes.data, kind, n, p, s0, s1)


def _plain(X: Any, kw: dict) -> bool:
    return (type(X) is np.ndarray and X.ndim == 2 and X.dtype in (np.float64, np.float32) and X.shape[0] >= 1
            and X.shape[1] >= 1 and (not kw or (kw == _INPLACE and X.flags.writeable))
            and not get_config()["array_api_dispatch"])


def _validated(est: Any, X: Any, reset: bool, **kw: Any) -> np.ndarray:
    if (not reset and _plain(X, kw) and X.shape[1] == est.__dict__.get("n_features_in_")
            and "feature_names_in_" not in est.__dict__):
        return X
    with config_context(assume_finite=True):
        return validate_data(est, X, reset=reset, dtype=FLOAT_DTYPES, ensure_all_finite="allow-nan", **kw)


def _checked(X: Any, **kw: Any) -> np.ndarray:
    if _plain(X, kw):
        return X
    with config_context(assume_finite=True):
        return check_array(X, dtype=FLOAT_DTYPES, ensure_all_finite="allow-nan", **kw)


def _fitted(est: Any) -> None:
    if "n_features_in_" not in est.__dict__:
        check_is_fitted(est)


def _validate_params(est: Any, partial: bool = False) -> None:
    from sklearn.utils.validation import _is_fitted

    if not get_config()["skip_parameter_validation"] and not (partial and _is_fitted(est)):
        est._validate_params()


def _param(v: Any, p: int, dtype: Any = None) -> np.ndarray | None:
    if not isinstance(v, np.ndarray) or v.shape != (p,) or v.dtype.kind != "f":
        return None
    if dtype is not None:
        v = v.astype(dtype, copy=False)
    return np.ascontiguousarray(v, dtype=np.float64)


_INPLACE = {"copy": False, "force_writeable": True}


def _affine(X: np.ndarray, op1: int, a: Any, op2: int, b: Any, clip: tuple | None = None, inplace: bool = False) -> tuple:
    m = _mat(X)
    if isinstance(m, str):
        return m, None
    n, p = X.shape
    if (op1 and a is None) or (op2 and b is None):
        return "fitted parameters are not per-column float arrays", None
    if inplace:
        if not X.flags.writeable:
            return "copy=False on a read-only array", None
        flags = ctypes.c_int32(0)
        lo, hi = (float(clip[0]), float(clip[1])) if clip else (0.0, 0.0)
        rc = _h().shira_prep_affine_inplace(*m, op1, _lib.ptr(a), op2, _lib.ptr(b), int(clip is not None), lo, hi,
                                            _threads(), ctypes.byref(flags))
        why = _why_flags(rc, flags.value)
        return (why, None) if why else (None, X)
    f_order = n > 1 and p > 1 and X.strides[1] > X.strides[0]
    out = np.empty((n, p), dtype=X.dtype, order="F" if f_order else "C")
    flags = ctypes.c_int32(0)
    lo, hi = (float(clip[0]), float(clip[1])) if clip else (0.0, 0.0)
    rc = _h().shira_prep_affine(*m, op1, _lib.ptr(a), op2, _lib.ptr(b), int(clip is not None), lo, hi, _threads(),
                                out.ctypes.data, int(f_order), ctypes.byref(flags))
    why = _why_flags(rc, flags.value)
    return (why, None) if why else (None, out)


def _std_last(est: Any, p: int, what: int) -> tuple | str:
    seen = np.asarray(est.n_samples_seen_)
    if seen.dtype.kind not in "iuf" or not bool(np.all(seen == np.floor(seen))):
        return "state from a weighted partial_fit"
    cnt = np.ascontiguousarray(np.repeat(seen, p) if seen.size == 1 else seen, dtype=np.int64)
    mean = _param(getattr(est, "mean_", None), p) if what >= 1 else None
    var = _param(getattr(est, "var_", None), p) if what == 2 else None
    if cnt.shape != (p,) or (what >= 1 and mean is None) or (what == 2 and var is None):
        return "previous state does not match the parameters"
    return mean, var, cnt


_GEMV: list = []
_GEMV_NAMES = (("cblas_dgemv$NEWLAPACK$ILP64", 1), ("scipy_cblas_dgemv64_", 1), ("cblas_dgemv64_", 1),
               ("scipy_cblas_dgemv", 0), ("cblas_dgemv", 0))


def _numpy_gemv() -> tuple | None:
    if _GEMV:
        return _GEMV[0]
    import sys

    libs = []
    if sys.platform == "darwin":
        libs = [ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")]
    else:
        libs = _lib._bundled("numpy", "libscipy_openblas64") + _lib._bundled("numpy", "libscipy_openblas")
    found = None
    for lb in libs:
        for name, ilp in _GEMV_NAMES:
            fn = getattr(lb, name, None) if hasattr(lb, name) else None
            if fn is not None and found is None:
                found = (ctypes.cast(fn, ctypes.c_void_p).value, ilp)
    if found is not None:
        rng = np.random.default_rng(20261118)
        A, w = rng.standard_normal((257, 5)) * 10.0 ** rng.integers(-6, 7, (257, 5)), rng.uniform(0.5, 2.0, 257)
        for order in "CF":
            M, y = np.asarray(A, order=order), np.empty(5)
            rc = _h().shira_prep_gemv(found[0], found[1], int(order == "F"), 257, 5, M.ctypes.data, w.ctypes.data,
                                      y.ctypes.data)
            if rc != 0 or y.tobytes() != np.matmul(w, M).tobytes():
                found = None
                break
    _GEMV.append(found)
    return found


def _std_weighted(est: Any, X: Any, sample_weight: Any) -> tuple:
    from sklearn.utils.validation import _check_sample_weight

    first = not hasattr(est, "n_samples_seen_")
    why = _container_why(X) or (first == hasattr(est, "scale_") and "inconsistent previous state")
    what = 2 if est.with_std else (1 if est.with_mean else 0)
    gemv = None if why or what == 0 else _numpy_gemv()
    if why or gemv is None:
        return why or ("weights with neither mean nor std" if what == 0 else "numpy's BLAS entry not reproduced"), None
    Xv = _validated(est, X, reset=first)
    m = _mat(Xv)
    if isinstance(m, str) or min(Xv.shape) < 2:
        return (m if isinstance(m, str) else "weighted sums: at least 2 rows and 2 columns only"), None
    w = np.ascontiguousarray(_check_sample_weight(sample_weight, Xv, dtype=Xv.dtype), dtype=np.float64)
    p = Xv.shape[1]
    last = (None, None, None)
    if not first:
        seen = np.asarray(est.n_samples_seen_)
        if seen.size == 1:
            seen = np.repeat(seen, p).astype(Xv.dtype)
        cnt0 = np.ascontiguousarray(seen, dtype=np.float64)
        last = (_param(getattr(est, "mean_", None), p), _param(getattr(est, "var_", None), p) if what == 2 else None, cnt0)
        if cnt0.shape != (p,) or last[0] is None or (what == 2 and last[1] is None):
            return "previous state does not match the parameters", None
    mean, var, scale, cnt = np.empty(p), np.empty(p), np.empty(p), np.empty(p)
    flags = ctypes.c_int32(0)
    rc = _h().shira_prep_std_fit_weighted(*m, what, w.ctypes.data, gemv[0], gemv[1], _lib.ptr(last[0]),
                                          _lib.ptr(last[1]), _lib.ptr(last[2]), mean.ctypes.data, var.ctypes.data,
                                          cnt.ctypes.data, scale.ctypes.data, ctypes.byref(flags))
    if rc != 0 or flags.value:
        return f"weighted sums: engine rc={rc} flags={flags.value} (weights, infinity or a column of zero weight)", None
    if _negative_var(est, var) and not _sites_ok(("std_sqrt",)):
        return "warning line of this scikit-learn not found", None
    if _negative_var(est, var):
        _warn_as_stock("std_sqrt", "invalid value encountered in sqrt")
    est.mean_ = mean
    est.var_ = var if what == 2 else None
    est.n_samples_seen_ = cnt[0] if cnt.max() == cnt.min() else cnt
    est.scale_ = scale if est.with_std else None
    return None, est


def _negative_var(est: Any, var: np.ndarray) -> bool:
    assert var.ndim == 1
    return bool(est.with_std) and bool(np.any(var < 0.0))


def std_partial_fit(est: Any, X: Any, y: Any = None, sample_weight: Any = None) -> tuple:
    _validate_params(est, partial=True)
    if _is_sp(X):
        return ("sparse X with sample_weight", None) if sample_weight is not None else _sp().std_fit(est, X)
    if sample_weight is not None:
        return _std_weighted(est, X, sample_weight)
    why = _container_why(X)
    first = not hasattr(est, "n_samples_seen_")
    if why or first == hasattr(est, "scale_"):
        return why or "inconsistent previous state", None
    Xv = _validated(est, X, reset=first)
    m = _mat(Xv)
    if isinstance(m, str):
        return m, None
    p = Xv.shape[1]
    what = 2 if est.with_std else (1 if est.with_mean else 0)
    last = (None, None, None) if first else _std_last(est, p, what)
    if isinstance(last, str):
        return last, None
    mean, var, scale, cnt = np.empty(p), np.empty(p), np.empty(p), np.empty(p, dtype=np.int64)
    flags = ctypes.c_int32(0)
    fit = _h().shira_prep_std_fit_sums if _std_sums(p) else _h().shira_prep_std_fit
    rc = fit(*m, what, _lib.ptr(last[0]), _lib.ptr(last[1]), _lib.ptr(last[2]), _threads(),
             mean.ctypes.data, var.ctypes.data, cnt.ctypes.data, scale.ctypes.data, ctypes.byref(flags))
    why = _why_flags(rc, flags.value)
    neg = what == 2 and _negative_var(est, var)
    if why or (flags.value & (_WARN_MEAN | _WARN_VAR) and not _sites_ok(("std_mean", "std_t", "std_corr"))) or (
            neg and not _sites_ok(("std_sqrt",))):
        return why or "warning lines of this scikit-learn not found", None
    for bit, names in ((_WARN_MEAN, ("std_mean",)), (_WARN_VAR, ("std_t", "std_corr"))):
        for name in names if flags.value & bit else ():
            _warn_as_stock(name, "invalid value encountered in divide")
    if neg:
        _warn_as_stock("std_sqrt", "invalid value encountered in sqrt")
    est.mean_ = mean if what >= 1 else None
    est.var_ = var if what == 2 else None
    seen = cnt.astype(np.float64) if what >= 1 else cnt
    est.n_samples_seen_ = seen[0] if seen.max() == seen.min() else seen
    est.scale_ = scale if est.with_std else None
    return None, est


def std_transform(est: Any, X: Any, copy: Any = None) -> tuple:
    _fitted(est)
    if _is_sp(X):
        return _sp().std_transform(est, X, copy)
    why = _container_why(X)
    if why:
        return why, None
    inplace = not (est.copy if copy is None else copy)
    Xv = _validated(est, X, reset=False, **(_INPLACE if inplace else {}))
    p = Xv.shape[1]
    a = _param(est.mean_, p, Xv.dtype) if est.with_mean else None
    b = _param(est.scale_, p, Xv.dtype) if est.with_std else None
    return _affine(Xv, int(bool(est.with_mean)), a, int(bool(est.with_std)), b, inplace=inplace)


def std_inverse(est: Any, X: Any, copy: Any = None) -> tuple:
    _fitted(est)
    if _is_sp(X):
        return _sp().std_inverse(est, X, copy)
    why = _container_why(X)
    if why:
        return why, None
    inplace = not (est.copy if copy is None else copy)
    Xv = _checked(X, **(_INPLACE if inplace else {}))
    p = Xv.shape[1]
    a = _param(est.scale_, p, Xv.dtype) if est.with_std else None
    b = _param(est.mean_, p, Xv.dtype) if est.with_mean else None
    return _affine(Xv, 2 if est.with_std else 0, a, 2 if est.with_mean else 0, b, inplace=inplace)


def _minmax_fit(est: Any, X: Any, abs_only: bool) -> tuple:
    _validate_params(est, partial=True)
    if abs_only and _is_sp(X):
        return _sp().maxabs_fit(est, X)
    fr = (0.0, 1.0) if abs_only else est.feature_range
    why = _container_why(X) or (fr[0] >= fr[1] and "feature_range is not increasing")
    if why:
        return why, None
    first = not hasattr(est, "n_samples_seen_")
    Xv = _validated(est, X, reset=first)
    m = _mat(Xv)
    if isinstance(m, str):
        return m, None
    n, p = Xv.shape
    names = ("max_abs_", "max_abs_") if abs_only else ("data_min_", "data_max_")
    last = (None, None) if first else tuple(_param(getattr(est, k, None), p) for k in names)
    if not first and (last[0] is None or last[1] is None):
        return "previous state is not per-column float arrays", None
    o = {k: np.zeros(p) for k in ("min", "max", "range", "scale", "min_")}
    flags = ctypes.c_int32(0)
    rc = _h().shira_prep_minmax_fit(*m, int(abs_only), _lib.ptr(last[0]), _lib.ptr(last[1]), float(fr[0]),
                                    float(fr[1]), _threads(), o["min"].ctypes.data, o["max"].ctypes.data,
                                    o["range"].ctypes.data, o["scale"].ctypes.data, o["min_"].ctypes.data,
                                    ctypes.byref(flags))
    why = _why_flags(rc, flags.value)
    if why or (flags.value & _EMPTY and not _sites_ok(("nanmin", "nanmax"))):
        return why or "warning lines of this scikit-learn not found", None
    for name in (("nanmax",) if abs_only else ("nanmin", "nanmax")) if flags.value & _EMPTY else ():
        _warn_as_stock(name, "All-NaN slice encountered")
    o = {k: v.astype(Xv.dtype, copy=False) for k, v in o.items()}
    est.n_samples_seen_ = n if first else est.n_samples_seen_ + n
    if abs_only:
        est.max_abs_, est.scale_ = o["max"], o["scale"]
    else:
        est.scale_, est.min_ = o["scale"], o["min_"]
        est.data_min_, est.data_max_, est.data_range_ = o["min"], o["max"], o["range"]
    return None, est


def minmax_partial_fit(est: Any, X: Any, y: Any = None) -> tuple:
    return _minmax_fit(est, X, abs_only=False)


def maxabs_partial_fit(est: Any, X: Any, y: Any = None) -> tuple:
    return _minmax_fit(est, X, abs_only=True)


def _clip_bounds(lo: Any, hi: Any, dtype: Any) -> tuple | str:
    lo, hi = float(np.asarray(lo, dtype=dtype)), float(np.asarray(hi, dtype=dtype))
    if (lo == 0.0 and np.signbit(lo)) or (hi == 0.0 and np.signbit(hi)):
        return "clip bound -0.0"
    return lo, hi


def minmax_transform(est: Any, X: Any) -> tuple:
    _fitted(est)
    why = _container_why(X)
    if why:
        return why, None
    Xv = _validated(est, X, reset=False, **({} if est.copy else _INPLACE))
    p = Xv.shape[1]
    clip = _clip_bounds(est.feature_range[0], est.feature_range[1], Xv.dtype) if est.clip else None
    if isinstance(clip, str):
        return clip, None
    return _affine(Xv, 2, _param(est.scale_, p), 2, _param(est.min_, p), clip, inplace=not est.copy)


def minmax_inverse(est: Any, X: Any) -> tuple:
    _fitted(est)
    why = _container_why(X)
    if why:
        return why, None
    Xv = _checked(X, **({} if est.copy else _INPLACE))
    p = Xv.shape[1]
    return _affine(Xv, 1, _param(est.min_, p), 1, _param(est.scale_, p), inplace=not est.copy)


def maxabs_transform(est: Any, X: Any) -> tuple:
    _fitted(est)
    if _is_sp(X):
        return _sp().maxabs_transform(est, X)
    why = _container_why(X)
    if why:
        return why, None
    Xv = _validated(est, X, reset=False, **({} if est.copy else _INPLACE))
    clip = (-1.0, 1.0) if getattr(est, "clip", False) else None
    return _affine(Xv, 0, None, 1, _param(est.scale_, Xv.shape[1]), clip, inplace=not est.copy)


def maxabs_inverse(est: Any, X: Any) -> tuple:
    _fitted(est)
    if _is_sp(X):
        return _sp().maxabs_inverse(est, X)
    why = _container_why(X)
    if why:
        return why, None
    Xv = _checked(X, **({} if est.copy else _INPLACE))
    return _affine(Xv, 2, _param(est.scale_, Xv.shape[1]), 0, None, inplace=not est.copy)


def robust_fit(est: Any, X: Any, y: Any = None) -> tuple:
    _validate_params(est)
    if _is_sp(X):
        return _sp().robust_fit(est, X)
    why = _container_why(X)
    if why:
        return why, None
    Xv = _validated(est, X, reset=True)
    q_min, q_max = est.quantile_range
    m = _mat(Xv)
    if isinstance(m, str) or not 0 <= q_min <= q_max <= 100:
        return (m if isinstance(m, str) else "quantile_range out of order"), None
    p = Xv.shape[1]
    adjust = 0.0
    if est.with_scaling and est.unit_variance:
        from scipy import stats

        adjust = float(stats.norm.ppf(q_max / 100.0) - stats.norm.ppf(q_min / 100.0))
        if adjust == 0.0:
            return "unit_variance with an empty quantile range", None
    center, scale = np.empty(p), np.empty(p)
    flags = ctypes.c_int32(0)
    fit = _h().shira_prep_robust_fit_tq if _tq_on(Xv) else _h().shira_prep_robust_fit
    rc = fit(*m, int(bool(est.with_centering)), int(bool(est.with_scaling)), float(q_min),
                                    float(q_max), adjust, _threads(), center.ctypes.data, scale.ctypes.data,
                                    ctypes.byref(flags))
    why = _why_flags(rc, flags.value)
    if why or (flags.value & _EMPTY and not _sites_ok(("median_small", "median", "percentile"))):
        return why or "warning lines of this numpy / scikit-learn not found", None
    empty = int(np.isnan(scale if est.with_scaling else center).sum()) if flags.value & _EMPTY else 0
    if empty == p:
        return "no column with an observed value", None
    if empty:
        if est.with_centering:
            _warn_as_stock("median_small" if Xv.shape[0] < 600 else "median", "All-NaN slice encountered", times=empty)
        if est.with_scaling:
            _warn_as_stock("percentile", "All-NaN slice encountered", times=empty)
    est.center_ = center.astype(Xv.dtype, copy=False) if est.with_centering else None
    est.scale_ = scale if est.with_scaling else None
    return None, est


def robust_transform(est: Any, X: Any) -> tuple:
    _fitted(est)
    if _is_sp(X):
        return _sp().robust_transform(est, X)
    why = _container_why(X)
    if why:
        return why, None
    Xv = _validated(est, X, reset=False, **({} if est.copy else _INPLACE))
    p = Xv.shape[1]
    a = _param(est.center_, p) if est.with_centering else None
    b = _param(est.scale_, p) if est.with_scaling else None
    return _affine(Xv, int(bool(est.with_centering)), a, int(bool(est.with_scaling)), b, inplace=not est.copy)


def robust_inverse(est: Any, X: Any) -> tuple:
    _fitted(est)
    if _is_sp(X):
        return _sp().robust_inverse(est, X)
    why = _container_why(X)
    if why:
        return why, None
    Xv = _checked(X, **({} if est.copy else _INPLACE))
    p = Xv.shape[1]
    a = _param(est.scale_, p) if est.with_scaling else None
    b = _param(est.center_, p) if est.with_centering else None
    return _affine(Xv, 2 if est.with_scaling else 0, a, 2 if est.with_centering else 0, b, inplace=not est.copy)


_STRATEGY = {"mean": 0, "median": 1, "most_frequent": 2, "constant": 3}


def _imp_missing(est: Any, X: np.ndarray) -> tuple | str:
    mv = est.missing_values
    if type(mv) not in (float, int):
        return f"missing_values of type {type(mv).__name__}"
    if mv != mv:
        return 1, 0.0
    cast = X.dtype.type(mv)
    return ("missing_values is not exact in the array's type", None) if float(cast) != mv else (0, float(cast))


def _imp_input(est: Any, X: Any, in_fit: bool) -> tuple:
    why = _container_why(X) or (est.strategy not in _STRATEGY and "strategy is a callable")
    why = why or (not in_fit and est._fit_dtype.kind == "O" and "fitted on object data")
    if why:
        return why, None, None, None
    dtype = None if est.strategy in ("most_frequent", "constant") else FLOAT_DTYPES
    kw = _INPLACE if (not in_fit and not est.copy) else {}
    try:
        with config_context(assume_finite=True):
            Xv = validate_data(est, X, reset=in_fit, dtype=dtype, ensure_all_finite="allow-nan", **kw)
    except (ValueError, TypeError) as exc:
        return f"validation: {exc}"[:120], None, None, None
    if not isinstance(Xv, np.ndarray) or Xv.ndim != 2:
        return "not a 2-D array", None, None, None
    m = _mat(Xv)
    miss = _imp_missing(est, Xv) if not isinstance(m, str) else m
    if isinstance(miss, str) or miss[1] is None:
        return (miss if isinstance(miss, str) else miss[0]), None, None, None
    fv = est.fill_value
    if est.strategy == "constant" and fv is not None and type(fv) not in (float, int):
        return f"fill_value of type {type(fv).__name__}", None, None, None
    return None, Xv, m, miss


def _imp_object_rule(est: Any) -> tuple | None:
    mv = est.missing_values
    if _hg() is None:
        return None
    if mv is None:
        return 0, id(None), id(float)
    if type(mv) is float and mv != mv:
        return 1, id(None), id(float)
    return None


def _imp_object_refs(Xv: np.ndarray) -> tuple:
    p = Xv.shape[1]
    cols = [_column(Xv[:, j]) for j in range(p)]
    if any(c is None or c[3] != "O" for c in cols):
        return None, None
    return (ctypes.c_void_p * p)(*[c[0] for c in cols]), np.array([c[2] for c in cols], dtype=np.int64)


def _imp_object_mask(Xv: np.ndarray, rule: tuple) -> np.ndarray | None:
    ptrs, strides = _imp_object_refs(Xv)
    if ptrs is None:
        return None
    n, p = Xv.shape
    mask, n_missing = np.empty((n, p), dtype=np.uint8), np.zeros(p, dtype=np.int64)
    rc = _hg().shira_prep_obj_missing_mask(ptrs, strides.ctypes.data, n, p, rule[0], rule[1], rule[2], _threads(),
                                           mask.ctypes.data, n_missing.ctypes.data)
    return mask.view(np.bool_) if rc == 0 else None


def _imp_object_fit(est: Any, X: Any) -> tuple | None:
    if est.strategy != "most_frequent" or _container_why(X):
        return None
    listed = isinstance(X, list) and any(isinstance(elem, str) for row in X for elem in row)
    if isinstance(X, np.ndarray):
        maybe = X.dtype == object
    elif hasattr(X, "iloc") and hasattr(X, "dtypes"):
        maybe = any(getattr(d, "kind", "O") == "O" for d in X.dtypes)
    else:
        maybe = listed
    rule = _imp_object_rule(est) if maybe else None
    if rule is None:
        return None
    dtype = object if listed else None
    try:
        with config_context(assume_finite=True):
            Xv = validate_data(est, X, reset=True, dtype=dtype, ensure_all_finite="allow-nan", copy=est.copy)
    except (ValueError, TypeError) as exc:
        return f"validation: {exc}"[:120], None
    if not isinstance(Xv, np.ndarray) or Xv.ndim != 2 or Xv.dtype != object or Xv.shape[0] < 1 or Xv.shape[1] < 1:
        return None
    ptrs, strides = _imp_object_refs(Xv)
    if ptrs is None:
        return "object columns the engine cannot address", None
    n, p = Xv.shape
    hg = _hg()
    nu, nm = np.zeros(p, dtype=np.int64), np.zeros(p, dtype=np.int64)
    flags, handle = ctypes.c_int32(0), ctypes.c_void_p(None)
    try:
        rc = hg.shira_prep_unique_str_cols_missing(ptrs, strides.ctypes.data, n, p, *_str_args(), rule[0], rule[1], rule[2],
                                                   _threads(), nu.ctypes.data, nm.ctypes.data, ctypes.byref(flags),
                                                   ctypes.byref(handle))
        why = _why_flags(rc, flags.value)
        if why or not handle.value:
            return why or "engine returned no result", None
        total = int(nu.sum())
        rep, counts = np.empty(total, dtype=np.int64), np.empty(total, dtype=np.int64)
        if hg.shira_prep_unique_str_take_all(handle, rep.ctypes.data, counts.ctypes.data) != 0:
            return "engine could not hand back the categories", None
    except Exception as exc:
        return f"str kernel: {type(exc).__name__}", None
    finally:
        if handle.value:
            fn = hg.shira_prep_unique_str_free
            fn.argtypes, fn.restype = [_P], None
            fn(handle)
    if est.add_indicator:
        mask = _imp_object_mask(Xv, rule)
        if mask is None:
            return "the missing mask could not be made", None
        est._fit_indicator(mask)
    else:
        est.indicator_ = None
    stat, off = np.empty(p, dtype=object), 0
    for j in range(p):
        k = int(nu[j])
        if k == 0:
            stat[j] = 0 if est.keep_empty_features else np.nan
        else:
            c = counts[off:off + k]
            stat[j] = Xv[int(rep[off + int(np.argmax(c))]), j]
        off += k
    est._fit_dtype = est._fill_dtype = Xv.dtype
    est.statistics_ = stat
    return None, est


def _imp_object_transform(est: Any, X: Any) -> tuple | None:
    import warnings

    from sklearn.utils._mask import _get_mask

    if est.strategy != "most_frequent" or getattr(est, "_fit_dtype", np.dtype(float)).kind != "O" or _container_why(X):
        return None
    rule = _imp_object_rule(est)
    if rule is None:
        return None
    try:
        with config_context(assume_finite=True):
            Xv = validate_data(est, X, reset=False, dtype=est._fit_dtype, force_writeable=True,
                               ensure_all_finite="allow-nan", copy=est.copy)
    except (ValueError, TypeError) as exc:
        return f"validation: {exc}"[:120], None
    statistics = est.statistics_
    if not isinstance(Xv, np.ndarray) or Xv.ndim != 2 or Xv.dtype != object or Xv.shape[0] < 1:
        return "not a 2-D object array", None
    if Xv.shape[1] != statistics.shape[0]:
        return "feature count differs from fit (stock raises)", None
    missing_mask = _imp_object_mask(Xv, rule)
    if missing_mask is None:
        return "the missing mask could not be made", None
    if est.keep_empty_features:
        valid_statistics = statistics.astype(est._fill_dtype, copy=False)
        valid_statistics_indexes = None
    else:
        invalid_mask = _get_mask(statistics, np.nan)
        valid_mask = np.logical_not(invalid_mask)
        valid_statistics = statistics[valid_mask].astype(est._fill_dtype, copy=False)
        valid_statistics_indexes = np.flatnonzero(valid_mask)
        if invalid_mask.any():
            invalid_features = np.arange(Xv.shape[1])[invalid_mask]
            if hasattr(est, "feature_names_in_"):
                invalid_features = est.feature_names_in_[invalid_features]
            warnings.warn("Skipping features without any observed values:"
                          f" {invalid_features}. At least one non-missing value is needed"
                          f" for imputation with strategy='{est.strategy}'.")
            Xv = Xv[:, valid_statistics_indexes]
    mask_valid_features = missing_mask if valid_statistics_indexes is None else missing_mask[:, valid_statistics_indexes]
    n_missing = np.sum(mask_valid_features, axis=0)
    values = np.repeat(valid_statistics, n_missing)
    coordinates = np.where(mask_valid_features.transpose())[::-1]
    Xv[coordinates] = values
    X_indicator = est._transform_indicator(missing_mask)
    return None, est._concatenate_indicator(Xv, X_indicator)


def imputer_fit(est: Any, X: Any, y: Any = None) -> tuple:
    from sklearn.impute import MissingIndicator

    _validate_params(est)
    if _is_sp(X):
        return _sp().imputer_fit(est, X)
    done = _imp_object_fit(est, X)
    if done is not None:
        return done
    why, Xv, m, miss = _imp_input(est, X, in_fit=True)
    if why:
        return why, None
    p = Xv.shape[1]
    stat, n_missing = np.empty(p), np.empty(p, dtype=np.int64)
    flags = ctypes.c_int32(0)
    fit = _h().shira_prep_impute_fit_tq if est.strategy == "median" and _tq_on(Xv) else _h().shira_prep_impute_fit
    rc = fit(*m, _STRATEGY[est.strategy], miss[0], miss[1], _threads(), stat.ctypes.data,
                                    n_missing.ctypes.data, ctypes.byref(flags))
    why = _why_flags(rc, flags.value)
    if why:
        return why, None
    est._fit_dtype = est._fill_dtype = Xv.dtype
    if est.add_indicator:
        ind = MissingIndicator(missing_values=est.missing_values, error_on_new=False)
        ind._precomputed, ind.n_features_in_, ind._n_features = True, p, p
        ind.features_ = np.flatnonzero(n_missing)
        est.indicator_ = ind
    else:
        est.indicator_ = None
    empty = n_missing == Xv.shape[0]
    if est.strategy == "constant":
        est.statistics_ = np.full(p, 0 if est.fill_value is None else est.fill_value, dtype=np.object_)
        if not est.keep_empty_features:
            est.statistics_[empty] = np.nan
    else:
        if est.keep_empty_features:
            stat[empty] = 0
        est.statistics_ = stat.astype(Xv.dtype, copy=False) if est.strategy == "median" else stat
    return None, est


def _like(X: np.ndarray) -> str | None:
    n, p = X.shape
    return None if n == 1 or p == 1 else ("F" if X.strides[1] > X.strides[0] else "C")


def imputer_transform(est: Any, X: Any) -> tuple:
    from sklearn.utils._mask import _get_mask

    _fitted(est)
    if _is_sp(X):
        return _sp().imputer_transform(est, X)
    done = _imp_object_transform(est, X)
    if done is not None:
        return done
    why, Xv, m, miss = _imp_input(est, X, in_fit=False)
    stats = est.statistics_
    if why or not isinstance(stats, np.ndarray) or stats.shape != (Xv.shape[1],):
        return why or "statistics_ does not match X", None
    n, p = Xv.shape
    invalid = np.zeros(p, dtype=bool) if est.keep_empty_features else _get_mask(stats, np.nan)
    cols = np.flatnonzero(np.logical_not(invalid)).astype(np.int64)
    dropped = bool(invalid.any())
    if cols.size == 0 or (dropped and not _sites_ok(("imputer_skip",))):
        return "no column with an observed value in fit", None
    try:
        fill = stats[np.logical_not(invalid)].astype(est._fill_dtype, copy=False).astype(Xv.dtype).astype(np.float64)
    except (ValueError, TypeError):
        return "statistics_ cannot be cast to X's type", None
    if est.strategy == "constant" and not np.can_cast(est._fill_dtype, Xv.dtype, casting="same_kind"):
        return "fill type cannot be cast to X's type", None
    feats = np.empty(0, dtype=np.int64)
    if est.add_indicator:
        ind = est.indicator_
        if ind is None or ind.features != "missing-only" or ind.sparse not in ("auto", False):
            return "indicator_ is not the default dense one", None
        feats = np.ascontiguousarray(ind.features_, dtype=np.int64)
    inplace = (not est.copy) and not dropped
    if inplace and not Xv.flags.writeable:
        return "copy=False on a read-only array", None
    if inplace and not est.add_indicator:
        flags = ctypes.c_int32(0)
        rc = _h().shira_prep_impute_inplace(*m, miss[0], miss[1], fill.ctypes.data, _threads(), ctypes.byref(flags))
        why = _why_flags(rc, flags.value)
        return (why, None) if why else (None, Xv)
    if dropped:
        names = np.arange(p)[invalid]
        names = est.feature_names_in_[names] if hasattr(est, "feature_names_in_") else names
        _warn_as_stock("imputer_skip", f"Skipping features without any observed values: {names}. At least one "
                       f"non-missing value is needed for imputation with strategy='{est.strategy}'.", UserWarning)
    x_like = (None if n == 1 or cols.size == 1 else "F") if dropped else _like(Xv)
    votes = [x_like]
    if est.add_indicator:
        k = feats.size
        votes.append(_like(Xv) if k == p else ("C" if k == 0 else None if k == 1 or n == 1 else "F"))
    votes = [v for v in votes if v]
    f_order = bool(votes) and all(v == "F" for v in votes)
    out = np.empty((n, cols.size + feats.size), dtype=Xv.dtype, order="F" if f_order else "C")
    flags = ctypes.c_int32(0)
    rc = _h().shira_prep_impute_transform(*m, miss[0], miss[1], fill.ctypes.data, cols.ctypes.data if dropped else None,
                                          cols.size, _lib.ptr(feats), feats.size, _threads(), out.ctypes.data,
                                          int(f_order), ctypes.byref(flags))
    why = _why_flags(rc, flags.value)
    if why:
        return why, None
    if inplace:
        rc = _h().shira_prep_impute_inplace(*m, miss[0], miss[1], fill.ctypes.data, _threads(), ctypes.byref(flags))
        why = _why_flags(rc, flags.value)
        if why:
            return why, None
    return None, out


_COL_KIND = {"float64": 0, "float32": 1, "int64": 2, "int32": 3,
             "int16": 4, "int8": 5, "uint8": 6, "uint16": 7, "uint32": 8, "bool": 6}


def _cats_ok(c: Any, kind: int) -> bool:
    if not isinstance(c, np.ndarray) or c.ndim != 1 or c.size == 0:
        return False
    if kind < 2:
        return c.dtype.kind == "f" and c.dtype.itemsize in (4, 8)
    return c.dtype.kind in "iub" and c.dtype != np.uint64


def _given_categories(est: Any, dtypes: list, found: list, handle_unknown: str) -> list | None:
    from sklearn.utils._encode import _check_unknown, _unique
    from sklearn.utils._missing import is_scalar_nan

    given = est.categories
    try:
        if len(given) != len(found):
            return None
        out = []
        for i, (vals, counts) in enumerate(found):
            dt = dtypes[i]
            cats = np.array(given[i], dtype=object if np.issubdtype(dt, np.str_) else dt)
            if cats.ndim != 1 or cats.size == 0 or (cats.dtype == object and isinstance(cats[0], bytes)):
                return None
            if any(is_scalar_nan(c) for c in cats[:-1]) or cats.size != len(_unique(cats)):
                return None
            if dt.kind not in "OUS":
                sorted_cats = np.sort(cats)
                stop_idx = -1 if np.isnan(sorted_cats[-1]) else None
                if np.any(sorted_cats[:stop_idx] != cats[:stop_idx]):
                    return None
            if handle_unknown == "error" and _check_unknown(vals, cats):
                return None
            if dt.kind in "OU":
                table = dict(zip(vals.tolist(), counts.tolist()))
                aligned = np.array([table.get(item, 0) for item in cats.tolist()], dtype=np.int64)
            else:
                present = np.isin(cats, vals, assume_unique=True)
                if vals.size and np.isnan(vals[-1]) and np.isnan(cats[-1]):
                    present[-1] = True
                aligned = np.zeros_like(cats, dtype=np.int64)
                aligned[present] = counts[np.searchsorted(vals, cats[present])]
            out.append((cats, aligned))
        return out
    except (ValueError, TypeError):
        return None
_SIGS.update({
    "shira_prep_unique": [_P, _I32, _I64, _I64, _I64, _P, _P, _P, _P, _P],
    "shira_prep_encode": [_P, _I32, _I64, _I64, _P, _P, _I64, _P, _I64, _P, _I64, _P, _P],
    "shira_prep_onehot": [_P, _P, _I64, _I64, _P, _I64, _I32, _P, _P, _P, _P, _P],
    "shira_prep_unique_rows": [_P, _I32, _I64, _I64, _I64, _I32, _P, _P, _P],
    "shira_prep_unique_rows_take": [_P, _I64, _P, _P, _P],
    "shira_prep_unique_rows_take_all": [_P, _P, _P, _P],
    "shira_prep_encode_rows": [_P, _I32, _I64, _I64, _I64, _P, _P, _P, _I32, _P, _P, _P, _P],
    "shira_prep_onehot_rows": [_P, _P, _I64, _I64, _P, _I64, _I32, _P, _P, _P, _P, _I32, _P],
    "shira_prep_unique_cols": [_P, _P, _P, _I64, _I64, _I32, _P, _P, _P],
    "shira_prep_encode_cols": [_P, _P, _P, _I64, _I64, _P, _P, _P, _I32, _P, _P, _P, _P],
    "shira_prep_ordinal_rows": [_P, _P, _I64, _I64, _P, _D, _I32, _D, _P, _I32],
    "shira_prep_onehot_inverse": [_P, _P, _I32, _P, _I32, _I64, _I64, _P, _I32, _P, _P],
    "shira_prep_onehot_inverse_dense": [_P, _I32, _I64, _I64, _I64, _P, _I32, _P, _P],
})
_STR_SIGS = {
    "shira_prep_unique_str": [_P, _I64, _I64, _P, _P, _I64, _P, _P, _P, _P],
    "shira_prep_encode_str": [_P, _I64, _I64, _P, _I64, _P, _P, _P, _I64, _P, _I64, _P, _P],
    "shira_prep_unique_str_cols": [_P, _P, _I64, _I64, _P, _P, _I32, _P, _P, _P],
    "shira_prep_unique_str_take_all": [_P, _P, _P],
    "shira_prep_unique_str_cols_missing": [_P, _P, _I64, _I64, _P, _P, _I32, _P, _P, _I32, _P, _P, _P, _P],
    "shira_prep_obj_missing_mask": [_P, _P, _I64, _I64, _I32, _P, _P, _I32, _P, _P],
}
_AS_UTF8: list = []
_GIL_LIB: list = []


def _hg() -> ctypes.PyDLL | None:
    import sysconfig

    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        return None
    if not _GIL_LIB:
        handle = ctypes.PyDLL(str(_lib.lib_path()))
        for name, args in _STR_SIGS.items():
            fn = getattr(handle, name)
            fn.argtypes, fn.restype = args, ctypes.c_int
        _GIL_LIB.append(handle)
    return _GIL_LIB[0]


def _free_rows(handle: ctypes.c_void_p) -> None:
    fn = _h().shira_prep_unique_rows_free
    fn.argtypes, fn.restype = [_P], None
    fn(handle)


def _str_args() -> tuple:
    if not _AS_UTF8:
        _AS_UTF8.append(ctypes.cast(ctypes.pythonapi.PyUnicode_AsUTF8AndSize, ctypes.c_void_p).value)
    return _AS_UTF8[0], id(str)


def _column(Xi: Any) -> tuple | None:
    if not isinstance(Xi, np.ndarray) or Xi.ndim != 1 or Xi.size == 0 or not Xi.flags.aligned:
        return None
    stride = Xi.strides[0] if Xi.size > 1 else Xi.itemsize
    kind = "O" if Xi.dtype == object else _COL_KIND.get(Xi.dtype.name)
    return None if stride <= 0 or kind is None else (Xi.ctypes.data, Xi.size, stride, kind)


def _as_matrix(X_list: list) -> tuple | None:
    first = X_list[0] if X_list else None
    if not isinstance(first, np.ndarray) or first.ndim != 1 or first.size == 0 or not first.flags.aligned:
        return None
    kind = _COL_KIND.get(first.dtype.name)
    n, item, p = first.size, first.itemsize, len(X_list)
    s0 = first.strides[0] if n > 1 else item * p
    if kind is None or s0 < item * p:
        return None
    base = first.ctypes.data
    for i, Xi in enumerate(X_list):
        if not isinstance(Xi, np.ndarray) or Xi.ndim != 1 or Xi.size != n or Xi.dtype != first.dtype or not Xi.flags.aligned:
            return None
        if (Xi.strides[0] if n > 1 else s0) != s0 or Xi.ctypes.data != base + i * item:
            return None
    return base, kind, n, p, s0


def _plain_matrix(X: Any) -> tuple | None:
    if type(X) is not np.ndarray or X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
        return None
    kind = _COL_KIND.get(X.dtype.name)
    if kind is None or not X.flags.c_contiguous or not X.flags.aligned:
        return None
    return X.ctypes.data, kind, X.shape[0], X.shape[1], X.strides[0]


def _object_columns(X: Any) -> tuple | None:
    if type(X) is not np.ndarray or X.ndim != 2 or X.dtype != object or X.shape[0] < 1 or X.shape[1] < 1:
        return None
    return [X[:, j] for j in range(X.shape[1])], X.shape[0], X.shape[1]


def _take_all(handle: ctypes.c_void_p, nu: np.ndarray, dtypes: list) -> list | str:
    off = np.zeros(nu.size + 1, dtype=np.int64)
    off[1:] = np.cumsum(nu)
    total = int(off[-1])
    vf, vi, cn = np.empty(total, dtype=np.float64), np.empty(total, dtype=np.int64), np.empty(total, dtype=np.int64)
    rc = _h().shira_prep_unique_rows_take_all(handle, vf.ctypes.data, vi.ctypes.data, cn.ctypes.data)
    if rc != 0:
        return f"engine rc={rc}"
    out: list = []
    for j, dt in enumerate(dtypes):
        if dt is None:
            out.append(None)
            continue
        a, b = int(off[j]), int(off[j + 1])
        out.append(((vf if dt.kind == "f" else vi)[a:b].astype(dt), cn[a:b].copy()))
    return out


def _unique_matrix(m: tuple, dtype: Any) -> list | str:
    ptr, kind, n, p, s0 = m
    h = _h()
    nu, flags, handle = np.zeros(p, dtype=np.int64), ctypes.c_int32(0), ctypes.c_void_p(None)
    rc = h.shira_prep_unique_rows(ptr, kind, n, p, s0, _threads(), nu.ctypes.data, ctypes.byref(flags), ctypes.byref(handle))
    try:
        why = _why_flags(rc, flags.value)
        if why or not handle.value:
            return why or "engine returned no result"
        return _take_all(handle, nu, [dtype] * p)
    finally:
        if handle.value:
            _free_rows(handle)


def _unique_col(Xi: Any) -> tuple | None:
    col = _column(Xi)
    if col is None:
        return None
    ptr, n, stride, kind = col
    cap, k, flags = 4096, ctypes.c_int64(0), ctypes.c_int32(0)
    for _ in range(2):
        counts = np.empty(cap, dtype=np.int64)
        if kind == "O":
            hg = _hg()
            if hg is None:
                return None
            rep = np.empty(cap, dtype=np.int64)
            try:
                rc = hg.shira_prep_unique_str(ptr, n, stride, *_str_args(), cap, rep.ctypes.data, counts.ctypes.data,
                                              ctypes.byref(k), ctypes.byref(flags))
            except Exception:
                return None
        else:
            vals = np.empty(cap, dtype=np.float64 if kind < 2 else np.int64)
            rc = _h().shira_prep_unique(ptr, kind, n, stride, cap, vals.ctypes.data if kind < 2 else None,
                                        vals.ctypes.data if kind >= 2 else None, counts.ctypes.data,
                                        ctypes.byref(k), ctypes.byref(flags))
        if rc != 0 or flags.value:
            return None
        if k.value <= cap:
            break
        cap = k.value
    cats = Xi[rep[:k.value]] if kind == "O" else vals[:k.value].astype(Xi.dtype)
    return cats, counts[:k.value].copy()


def _unique_str_cols(X_list: list, found: list) -> str | None:
    hg = _hg()
    refs = [(_column(Xi) if found[i] is None else None) for i, Xi in enumerate(X_list)]
    idx = [i for i, r in enumerate(refs) if r is not None and r[3] == "O"]
    if hg is None or not idx or len({refs[i][1] for i in idx}) != 1:
        return None
    p, n = len(X_list), refs[idx[0]][1]
    ptrs = (ctypes.c_void_p * p)(*[refs[i][0] if i in idx else None for i in range(p)])
    strides = np.array([refs[i][2] if i in idx else 0 for i in range(p)], dtype=np.int64)
    nu, flags, handle = np.zeros(p, dtype=np.int64), ctypes.c_int32(0), ctypes.c_void_p(None)
    try:
        rc = hg.shira_prep_unique_str_cols(ptrs, strides.ctypes.data, n, p, *_str_args(), _threads(), nu.ctypes.data,
                                           ctypes.byref(flags), ctypes.byref(handle))
        why = _why_flags(rc, flags.value)
        if why or not handle.value:
            return why or "engine returned no result"
        total = int(nu.sum())
        rep, counts = np.empty(total, dtype=np.int64), np.empty(total, dtype=np.int64)
        rc = hg.shira_prep_unique_str_take_all(handle, rep.ctypes.data, counts.ctypes.data)
        if rc != 0:
            return f"engine rc={rc}"
    except Exception as exc:
        return f"str kernel: {type(exc).__name__}"
    finally:
        if handle.value:
            fn = hg.shira_prep_unique_str_free
            fn.argtypes, fn.restype = [_P], None
            fn(handle)
    off = 0
    for j in idx:
        k = int(nu[j])
        found[j] = (X_list[j][rep[off:off + k]], counts[off:off + k].copy())
        off += k
    return None


def _encode_matrix(m: tuple | None, cats: list, X_int: np.ndarray, X_mask: np.ndarray) -> list | str | None:
    if m is None or X_int.dtype != np.int64 or not X_int.flags.c_contiguous or not X_mask.flags.c_contiguous:
        return None
    ptr, kind, n, p, s0 = m
    parts = []
    for c in cats:
        if not _cats_ok(c, kind):
            return None
        parts.append(np.ascontiguousarray(c, dtype=np.float64 if kind < 2 else np.int64))
    if len(parts) != p:
        return None
    off = np.zeros(p + 1, dtype=np.int64)
    off[1:] = np.cumsum([c.size for c in parts])
    cat = np.concatenate(parts)
    unknown, flags = np.zeros(p, dtype=np.int64), ctypes.c_int32(0)
    rc = _h().shira_prep_encode_rows(ptr, kind, n, p, s0, cat.ctypes.data if kind < 2 else None,
                                     cat.ctypes.data if kind >= 2 else None, off.ctypes.data, _threads(),
                                     X_int.ctypes.data, X_mask.ctypes.data, unknown.ctypes.data, ctypes.byref(flags))
    why = _why_flags(rc, flags.value)
    return why if why else unknown.tolist()


def _col_refs(X_list: list) -> tuple | None:
    refs = [_column(Xi) for Xi in X_list]
    if not refs or any(r is None for r in refs) or len({r[1] for r in refs}) != 1:
        return None
    num = [i for i, r in enumerate(refs) if r[3] != "O"]
    if len(num) < 2:
        return None
    p = len(refs)
    ptrs = (ctypes.c_void_p * p)(*[None if r[3] == "O" else r[0] for r in refs])
    kinds = np.array([-1 if r[3] == "O" else r[3] for r in refs], dtype=np.int32)
    strides = np.array([r[2] for r in refs], dtype=np.int64)
    return ptrs, kinds, strides, refs[0][1], num


def _unique_cols(X_list: list) -> list | str | None:
    c = _col_refs(X_list)
    if c is None:
        return None
    ptrs, kinds, strides, n, num = c
    p, h = len(X_list), _h()
    nu, flags, handle = np.zeros(p, dtype=np.int64), ctypes.c_int32(0), ctypes.c_void_p(None)
    rc = h.shira_prep_unique_cols(ptrs, kinds.ctypes.data, strides.ctypes.data, n, p, _threads(), nu.ctypes.data,
                                  ctypes.byref(flags), ctypes.byref(handle))
    try:
        why = _why_flags(rc, flags.value)
        if why or not handle.value:
            return why or "engine returned no result"
        return _take_all(handle, nu, [X_list[j].dtype if kinds[j] >= 0 else None for j in range(p)])
    finally:
        if handle.value:
            _free_rows(handle)


def _encode_cols(X_list: list, cats: list, X_int: np.ndarray, X_mask: np.ndarray) -> list | str | None:
    c = _col_refs(X_list)
    if c is None or X_int.dtype != np.int64 or not X_int.flags.c_contiguous or not X_mask.flags.c_contiguous:
        return None
    ptrs, kinds, strides, n, num = c
    p = len(X_list)
    if len(cats) != p:
        return None
    sizes = np.zeros(p, dtype=np.int64)
    for j in num:
        cj = cats[j]
        if not _cats_ok(cj, int(kinds[j])):
            return None
        sizes[j] = cj.size
    off = np.zeros(p + 1, dtype=np.int64)
    off[1:] = np.cumsum(sizes)
    cat_f, cat_i = np.zeros(int(off[-1]), dtype=np.float64), np.zeros(int(off[-1]), dtype=np.int64)
    for j in num:
        (cat_f if kinds[j] < 2 else cat_i)[off[j]:off[j + 1]] = cats[j]
    unknown, flags = np.zeros(p, dtype=np.int64), ctypes.c_int32(0)
    rc = _h().shira_prep_encode_cols(ptrs, kinds.ctypes.data, strides.ctypes.data, n, p, cat_f.ctypes.data,
                                     cat_i.ctypes.data, off.ctypes.data, _threads(), X_int.ctypes.data,
                                     X_mask.ctypes.data, unknown.ctypes.data, ctypes.byref(flags))
    why = _why_flags(rc, flags.value)
    if why:
        return why
    out: list = [None] * p
    for j in num:
        out[j] = int(unknown[j])
    return out


_FRAME_FAST_CELLS = 500_000


def _one_block(X: Any) -> bool:
    head = X.iloc[:1]
    a, b = head.to_numpy(), head.iloc[:, 0].to_numpy()
    return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and bool(np.shares_memory(a, b))


def _frame_columns(X: Any) -> tuple | None:
    if type(X).__module__.partition(".")[0] != "pandas" or getattr(X, "ndim", 0) != 2 or not hasattr(X, "iloc"):
        return None
    n, p = X.shape
    if n < 1 or p < 1:
        return None
    dts = X.dtypes.to_numpy()
    if any(not isinstance(d, np.dtype) or d.name not in _COL_KIND for d in dts):
        return None
    if all(d == dts[0] for d in dts) and (n * p <= _FRAME_FAST_CELLS or _one_block(X)):
        A = X.to_numpy()
        if isinstance(A, np.ndarray) and A.dtype == dts[0] and A.shape == (n, p):
            return [A[:, j] for j in range(p)], n, p
    cols = [s.to_numpy() for _, s in X.items()]
    if len(cols) != p or any(not isinstance(c, np.ndarray) or c.dtype != d or c.shape != (n,) for c, d in zip(cols, dts)):
        return None
    return cols, n, p


def _encode_col(Xi: Any, cats: np.ndarray, X_int: np.ndarray, X_mask: np.ndarray, i: int) -> int | None:
    col = _column(Xi)
    if col is None or not isinstance(cats, np.ndarray) or cats.ndim != 1 or cats.size == 0:
        return None
    ptr, n, stride, kind = col
    codes, valid = X_int.ctypes.data + 8 * i, X_mask.ctypes.data + i
    cs, vs = X_int.strides[0], X_mask.strides[0]
    unknown, flags = ctypes.c_int64(0), ctypes.c_int32(0)
    if kind == "O":
        hg = _hg()
        if hg is None or cats.dtype != object:
            return None
        ck = np.ascontiguousarray(cats)
        try:
            rc = hg.shira_prep_encode_str(ptr, n, stride, ck.ctypes.data, ck.size, *_str_args(), codes, cs, valid, vs,
                                          ctypes.byref(unknown), ctypes.byref(flags))
        except Exception:
            return None
    else:
        if not _cats_ok(cats, kind):
            return None
        ck = np.ascontiguousarray(cats, dtype=np.float64 if kind < 2 else np.int64)
        rc = _h().shira_prep_encode(ptr, kind, n, stride, ck.ctypes.data if kind < 2 else None,
                                    ck.ctypes.data if kind >= 2 else None, ck.size, codes, cs, valid, vs,
                                    ctypes.byref(unknown), ctypes.byref(flags))
    return None if rc != 0 or flags.value else unknown.value


def encoder_fit(est: Any, X: Any, handle_unknown: str = "error", ensure_all_finite: Any = True,
                return_counts: bool = False, return_and_ignore_missing_for_infrequent: bool = False) -> tuple:
    from sklearn.utils._missing import is_scalar_nan

    if hasattr(X, "tocsr"):
        return "sparse X", None
    direct = _plain_matrix(X)
    fast = None if direct is not None else (_frame_columns(X) or _object_columns(X))
    if direct is not None:
        X_list, n_samples, n_features = [], direct[2], direct[3]
    elif fast is not None:
        X_list, n_samples, n_features = fast
    else:
        with config_context(assume_finite=True):
            try:
                X_list, n_samples, n_features = est._check_X(X, ensure_all_finite=ensure_all_finite)
            except (ValueError, TypeError) as exc:
                return f"validation: {exc}"[:120], None
    matrix = direct if direct is not None else _as_matrix(X_list)
    found = None
    if matrix is not None:
        found = _unique_matrix(matrix, X.dtype if direct is not None else X_list[0].dtype)
    if isinstance(found, str):
        return found, None
    if found is None:
        found = _unique_cols(X_list)
        if isinstance(found, str):
            return found, None
        found = found or [None] * len(X_list)
        why = _unique_str_cols(X_list, found)
        if why:
            return why, None
        for i, Xi in enumerate(X_list):
            if found[i] is not None:
                continue
            res = _unique_col(Xi)
            if res is None:
                return f"column {i} ({getattr(Xi, 'dtype', '?')}) is not one the engine takes", None
            found[i] = res
    if est.categories != "auto":
        dts = [X.dtype] * n_features if direct is not None else [Xi.dtype for Xi in X_list]
        found = _given_categories(est, dts, found, handle_unknown)
        if found is None:
            return "categories given by the caller that stock must judge (values outside them, order, duplicates or types)", None
    est._check_infrequent_enabled()
    validate_data(est, X=X, reset=True, skip_check_array=True)
    est.n_features_in_ = n_features
    est.categories_ = [cats for cats, _ in found]
    category_counts = [counts for _, counts in found]
    output: dict[str, Any] = {"n_samples": n_samples}
    if return_counts:
        output["category_counts"] = category_counts
    missing_indices = {}
    if return_and_ignore_missing_for_infrequent:
        for feature_idx, cats in enumerate(est.categories_):
            if is_scalar_nan(cats[-1]):
                missing_indices[feature_idx] = cats.size - 1
        output["missing_indices"] = missing_indices
    if est._infrequent_enabled:
        est._fit_infrequent_category_mapping(n_samples, category_counts, missing_indices)
    return None, output


def encoder_transform(est: Any, X: Any, handle_unknown: str = "error", ensure_all_finite: Any = True,
                      warn_on_unknown: bool = False, ignore_category_indices: Any = None) -> tuple:
    import warnings

    if hasattr(X, "tocsr"):
        return "sparse X", None
    direct = _plain_matrix(X)
    fast = None if direct is not None else (_frame_columns(X) or _object_columns(X))
    if direct is not None:
        X_list, n_samples, n_features = [], direct[2], direct[3]
    elif fast is not None:
        X_list, n_samples, n_features = fast
    else:
        with config_context(assume_finite=True):
            try:
                X_list, n_samples, n_features = est._check_X(X, ensure_all_finite=ensure_all_finite)
            except (ValueError, TypeError) as exc:
                return f"validation: {exc}"[:120], None
    matrix = direct if direct is not None else _as_matrix(X_list)
    validate_data(est, X=X, reset=False, skip_check_array=True)
    if n_features != len(est.categories_) or n_samples == 0:
        return "feature count differs from fit", None
    X_int = np.empty((n_samples, n_features), dtype=int)
    X_mask = np.empty((n_samples, n_features), dtype=bool)
    unknowns = _encode_matrix(matrix, est.categories_, X_int, X_mask)
    if unknowns is None and direct is not None:
        return "categories of another kind than X", None
    if isinstance(unknowns, str):
        return unknowns, None
    if unknowns is None:
        unknowns = _encode_cols(X_list, est.categories_, X_int, X_mask)
        if isinstance(unknowns, str):
            return unknowns, None
        unknowns = unknowns or [None] * n_features
        for i in range(n_features):
            if unknowns[i] is not None:
                continue
            unknown = _encode_col(X_list[i], est.categories_[i], X_int, X_mask, i)
            if unknown is None:
                return f"column {i} ({getattr(X_list[i], 'dtype', '?')}) is not one the engine takes", None
            unknowns[i] = unknown
    columns_with_unknown = []
    for i, unknown in enumerate(unknowns):
        if unknown and handle_unknown == "error":
            return "unseen categories with handle_unknown='error' (stock raises)", None
        if unknown and warn_on_unknown:
            columns_with_unknown.append(i)
    if columns_with_unknown:
        tail = ("These unknown categories will be encoded as the infrequent category."
                if handle_unknown == "infrequent_if_exist" else "These unknown categories will be encoded as all zeros")
        warnings.warn(f"Found unknown categories in columns {columns_with_unknown} during transform. {tail}", UserWarning)
    est._map_infrequent_categories(X_int, X_mask, ignore_category_indices)
    return None, (X_int, X_mask)


def onehot_transform(self: Any, X: Any) -> Any:
    from scipy import sparse
    from sklearn.utils._set_output import _get_output_config

    stock = type(self)._shira_base.transform
    stock = getattr(stock, "__wrapped__", stock)
    check_is_fitted(self)
    plain = (getattr(self, "_drop_idx_after_grouping", 0) is None and self.handle_unknown != "warn"
             and np.dtype(self.dtype) == np.float64 and _get_output_config("transform", estimator=self)["dense"] == "default")
    if not plain:
        return stock(self, X)
    X_int, X_mask = self._transform(X, handle_unknown=self.handle_unknown, ensure_all_finite="allow-nan",
                                    warn_on_unknown=False)
    n, p = X_int.shape
    feature_indices = np.cumsum([0] + self._n_features_outs)
    n_out = int(feature_indices[-1])
    if n == 0 or n_out == 0 or not X_int.flags.c_contiguous or not X_mask.flags.c_contiguous:
        return stock(self, X)
    offsets = np.ascontiguousarray(feature_indices[:-1], dtype=np.int64)
    nnz = ctypes.c_int64(0)
    h, th = _h(), _threads()
    if not self.sparse_output:
        out = np.zeros((n, n_out))
        rc = h.shira_prep_onehot_rows(X_int.ctypes.data, X_mask.ctypes.data, n, p, offsets.ctypes.data, n_out, 0, None,
                                      None, None, out.ctypes.data, th, ctypes.byref(nnz))
        assert rc == 0, f"one-hot assembly rc={rc}"
        return out
    rc = h.shira_prep_onehot_rows(X_int.ctypes.data, X_mask.ctypes.data, n, p, offsets.ctypes.data, n_out, 0, None, None,
                                  None, None, th, ctypes.byref(nnz))
    idx = np.int32 if max(n, n_out, nnz.value) < 2**31 - 1 else np.int64
    indptr, indices = np.empty(n + 1, dtype=idx), np.empty(nnz.value, dtype=idx)
    data = np.empty(nnz.value)
    rc = rc or h.shira_prep_onehot_rows(X_int.ctypes.data, X_mask.ctypes.data, n, p, offsets.ctypes.data, n_out,
                                        int(idx is np.int64), indptr.ctypes.data, indices.ctypes.data, data.ctypes.data,
                                        None, th, ctypes.byref(nnz))
    assert rc == 0, f"one-hot assembly rc={rc}"
    return sparse.csr_matrix((data, indices, indptr), shape=(n, n_out), dtype=self.dtype)


def onehot_inverse(self: Any, X: Any) -> tuple:
    from scipy import sparse

    check_is_fitted(self)
    is_csr = sparse.issparse(X) and X.format == "csr"
    if sparse.issparse(X) and not is_csr:
        return "a sparse matrix that is not CSR", None
    X = check_array(X, accept_sparse="csr")
    if X.dtype not in (np.float64, np.float32) or X.shape[0] < 1:
        return "data that is not float64 / float32", None
    if is_csr:
        if X.indices.dtype != X.indptr.dtype or X.indices.dtype not in (np.int32, np.int64):
            return "a CSR matrix whose index arrays are not both int32 or both int64", None
        if not X.has_canonical_format:
            return "a CSR matrix with unsorted or duplicate column indices", None
    elif not (isinstance(X, np.ndarray) and X.ndim == 2 and X.flags.c_contiguous and X.flags.aligned):
        return "a dense array that is not C-ordered", None
    n_samples, _ = X.shape
    n_features = len(self.categories_)
    n_features_out = np.sum(self._n_features_outs)
    msg = "Shape of the passed X data is not correct. Expected {0} columns, got {1}."
    if X.shape[1] != n_features_out:
        raise ValueError(msg.format(n_features_out, X.shape[1]))
    transformed_features = [self._compute_transformed_categories(i, remove_dropped=False) for i, _ in enumerate(self.categories_)]
    dt = np.result_type(*[cat.dtype for cat in transformed_features])
    X_tr = np.empty((n_samples, n_features), dtype=dt)
    kept = [self._remove_dropped_categories(transformed_features[i], i) for i in range(n_features)]
    offsets = np.zeros(n_features + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([c.shape[0] for c in kept])
    if int(offsets[-1]) != X.shape[1]:
        return "the features' column blocks do not add up to X's columns", None
    labels_all = np.empty((n_samples, n_features), dtype=np.int64)
    zero_all = np.empty((n_samples, n_features), dtype=np.uint8)
    kind = 1 if X.dtype == np.float32 else 0
    if is_csr:
        rc = _h().shira_prep_onehot_inverse(X.indptr.ctypes.data, X.indices.ctypes.data, int(X.indices.dtype == np.int64),
                                            X.data.ctypes.data, kind, n_samples, n_features, offsets.ctypes.data,
                                            _threads(), labels_all.ctypes.data, zero_all.ctypes.data)
    else:
        rc = _h().shira_prep_onehot_inverse_dense(X.ctypes.data, kind, n_samples, X.strides[0], n_features,
                                                  offsets.ctypes.data, _threads(), labels_all.ctypes.data,
                                                  zero_all.ctypes.data)
    if rc != 0:
        return f"engine rc={rc}", None
    found_unknown = {}
    infrequent_indices = self._infrequent_indices if self._infrequent_enabled else [None] * n_features
    for i in range(n_features):
        cats_wo_dropped = kept[i]
        n_categories = cats_wo_dropped.shape[0]
        if n_categories == 0:
            X_tr[:, i] = self.categories_[i][self._drop_idx_after_grouping[i]]
            continue
        labels = labels_all[:, i]
        X_tr[:, i] = cats_wo_dropped[labels]
        all_zero = zero_all[:, i].astype(bool)
        if self.handle_unknown == "ignore" or (self.handle_unknown in ("infrequent_if_exist", "warn") and infrequent_indices[i] is None):
            unknown = all_zero
            if unknown.any():
                if self._drop_idx_after_grouping is None or self._drop_idx_after_grouping[i] is None:
                    found_unknown[i] = unknown
                else:
                    X_tr[unknown, i] = self.categories_[i][self._drop_idx_after_grouping[i]]
        else:
            dropped = all_zero
            if dropped.any():
                if self._drop_idx_after_grouping is None:
                    all_zero_samples = np.flatnonzero(dropped)
                    raise ValueError(f"Samples {all_zero_samples} can not be inverted when drop=None and handle_unknown='error' "
                                     "because they contain all zeros")
                drop_idx = self._drop_idx_after_grouping[i]
                X_tr[dropped, i] = transformed_features[i][drop_idx]
    if found_unknown:
        if X_tr.dtype != object:
            X_tr = X_tr.astype(object)
        for idx, mask in found_unknown.items():
            X_tr[mask, idx] = None
    return None, X_tr


def ordinal_transform(self: Any, X: Any) -> Any:
    stock = type(self)._shira_base.transform
    stock = getattr(stock, "__wrapped__", stock)
    check_is_fitted(self, "categories_")
    if np.dtype(self.dtype) != np.float64:
        return stock(self, X)
    X_int, X_mask = self._transform(X, handle_unknown=self.handle_unknown, ensure_all_finite="allow-nan",
                                    ignore_category_indices=self._missing_indices)
    n, p = X_int.shape
    use_unknown = self.handle_unknown == "use_encoded_value"
    ok = (n > 0 and p > 0 and X_int.dtype == np.int64 and X_int.flags.c_contiguous and X_mask.flags.c_contiguous
          and isinstance(self.encoded_missing_value, (int, float, np.integer, np.floating))
          and (not use_unknown or isinstance(self.unknown_value, (int, float, np.integer, np.floating))))
    if not ok:
        X_trans = X_int.astype(self.dtype, copy=False)
        for cat_idx, missing_idx in self._missing_indices.items():
            X_missing_mask = X_int[:, cat_idx] == missing_idx
            X_trans[X_missing_mask, cat_idx] = self.encoded_missing_value
        if use_unknown:
            X_trans[~X_mask] = self.unknown_value
        return X_trans
    missing = np.full(p, -1, dtype=np.int64)
    for cat_idx, missing_idx in self._missing_indices.items():
        missing[cat_idx] = missing_idx
    out = np.empty((n, p), dtype=np.float64)
    rc = _h().shira_prep_ordinal_rows(X_int.ctypes.data, X_mask.ctypes.data, n, p, missing.ctypes.data,
                                      float(self.encoded_missing_value), int(use_unknown),
                                      float(self.unknown_value) if use_unknown else 0.0, out.ctypes.data, _threads())
    assert rc == 0, f"ordinal assembly rc={rc}"
    return out


ROUTES: dict[str, dict[str, dict[str, Callable]]] = {
    "sklearn.preprocessing": {
        "StandardScaler": {"partial_fit": std_partial_fit, "transform": std_transform,
                           "inverse_transform": std_inverse},
        "MinMaxScaler": {"partial_fit": minmax_partial_fit, "transform": minmax_transform,
                         "inverse_transform": minmax_inverse},
        "MaxAbsScaler": {"partial_fit": maxabs_partial_fit, "transform": maxabs_transform,
                         "inverse_transform": maxabs_inverse},
    },
}
ROUTES["sklearn.preprocessing"]["RobustScaler"] = {"fit": robust_fit, "transform": robust_transform,
                                                   "inverse_transform": robust_inverse}
ROUTES["sklearn.impute"] = {"SimpleImputer": {"fit": imputer_fit, "transform": imputer_transform}}
PLAIN: dict[str, dict[str, Callable]] = {}
ROUTES["sklearn.preprocessing"].update({
    "OneHotEncoder": {"_fit": encoder_fit, "_transform": encoder_transform, "inverse_transform": onehot_inverse},
    "OrdinalEncoder": {"_fit": encoder_fit, "_transform": encoder_transform}})
PLAIN["OneHotEncoder"] = {"transform": onehot_transform}
PLAIN["OrdinalEncoder"] = {"transform": ordinal_transform}


def _routed(base: Any, name: str, mname: str, fn: Callable, record: Callable) -> Callable:
    stock = getattr(base, mname)
    raw = getattr(stock, "__wrapped__", stock) if mname in ("transform", "fit_transform") else stock

    @functools.wraps(raw)
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            why, out = fn(self, *args, **kwargs)
        except (RuntimeError, AssertionError) as exc:
            why, out = f"engine: {exc}", None
        if why is None:
            record("shira", name)
            return out
        out = raw(self, *args, **kwargs)
        record("sklearn", f"{name}.{mname}", str(why))
        return out

    return method


def _stock_logged(base: Any, name: str, mname: str, record: Callable) -> Callable:
    stock = getattr(base, mname)
    raw = getattr(stock, "__wrapped__", stock) if mname == "fit_transform" else stock

    @functools.wraps(raw)
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = raw(self, *args, **kwargs)
        record("sklearn", name, WHY_STOCK)
        return out

    return method


def make_class(module: str, name: str, methods: dict[str, Callable], record: Callable, here: str) -> tuple:
    base = getattr(importlib.import_module(module), name)
    ns: dict[str, Any] = {"__module__": here, "__doc__": base.__doc__, "_shira_base": base,
                          "_shira_kind": "methods" if methods else "stock"}
    for mname, fn in methods.items():
        ns[mname] = _routed(base, name, mname, fn, record)
    for mname, fn in PLAIN.get(name, {}).items():
        ns[mname] = functools.wraps(getattr(getattr(base, mname), "__wrapped__", getattr(base, mname)))(fn)
    if not methods:
        for mname in ("fit", "fit_transform"):
            if mname in base.__dict__:
                ns[mname] = _stock_logged(base, name, mname, record)
    return base, type(name, (base,), ns)


def install(ns: dict, classes: dict, record: Callable) -> None:
    tables = [(mod, n, fns) for mod, t in ROUTES.items() for n, fns in t.items()]
    for module, name, fns in tables:
        assert name not in classes, f"{name} already has a drop-in class"
        base, cls = make_class(module, name, fns, record, ns["__name__"])
        ns[name] = cls
        classes[name] = (module, base, cls)
    assert all(n in classes for t in ROUTES.values() for n in t)
