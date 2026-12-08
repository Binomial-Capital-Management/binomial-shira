from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
from scipy import sparse

from . import _lib
from . import _sk_dropin_prep as dp

_P, _I32, _I64, _D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_SP_SIGS = {
    "shira_prep_sp_to_cols": [_P, _I32, _P, _P, _I32, _I64, _I64, _I64, _I32, _P, _P, _P, _P, _P, _P],
    "shira_prep_sp_canonical": [_P, _P, _I32, _I64, _I64, _I64, _I32, _P],
    "shira_prep_sp_stats": [_P, _I32, _P, _I64, _I64, _I32, _I32, _P, _P, _P, _P, _P, _I32, _P],
    "shira_prep_sp_csr_mean_var": [_P, _I32, _P, _P, _I32, _I64, _I64, _I64, _I32, _P, _P, _P, _P],
    "shira_prep_sp_impute_fit": [_P, _I32, _P, _I64, _I64, _I32, _I32, _D, _I32, _D, _P, _I32, _P],
    "shira_prep_sp_apply": [_P, _I32, _P, _P, _I32, _I64, _I64, _I32, _P, _I64, _I32, _I32, _I32, _D, _P, _I32, _P],
}
_declared: list = []


def _hs() -> ctypes.CDLL:
    handle = dp._h()
    if not _declared:
        for name, args in _SP_SIGS.items():
            fn = getattr(handle, name)
            fn.argtypes, fn.restype = args, ctypes.c_int
        _declared.append(True)
    return handle


_BOTH = ("csr", "csc")
_CSR_DIRECT = 1 << 18
_FUSED: list = []


def is_sparse(X: Any) -> bool:
    return sparse.issparse(X)


def _parts(X: Any) -> tuple | str:
    if X.format not in _BOTH:
        return f"sparse format {X.format}"
    n, p = X.shape
    if n == 0 or p == 0:
        return "empty matrix"
    data, ind, ptr = X.data, X.indices, X.indptr
    if data.dtype not in (np.float64, np.float32):
        return f"dtype {data.dtype}"
    if ind.dtype != ptr.dtype or ind.dtype not in (np.int32, np.int64):
        return "index arrays that are not both int32 or both int64"
    nnz = int(ptr[-1])
    if data.size != nnz or ind.size != nnz or ptr.size != (n if X.format == "csr" else p) + 1:
        return "arrays longer than the stored values"
    if not (data.flags.c_contiguous and ind.flags.c_contiguous and ptr.flags.c_contiguous and data.flags.aligned):
        return "arrays that are not contiguous"
    return data, ind, ptr, (0 if data.dtype == np.float64 else 1), (0 if ind.dtype == np.int32 else 1), nnz


def _columns(X: Any) -> tuple | str:
    parts = _parts(X)
    if isinstance(parts, str):
        return parts
    data, ind, ptr, kind, ik, nnz = parts
    n, p = X.shape
    if X.format == "csc":
        return data, np.ascontiguousarray(ptr, dtype=np.int64), kind
    out, colptr = np.empty(nnz, dtype=data.dtype), np.empty(p + 1, dtype=np.int64)
    rc = _hs().shira_prep_sp_to_cols(data.ctypes.data, kind, ind.ctypes.data, ptr.ctypes.data, ik, n, p, nnz,
                                       dp._threads(), out.ctypes.data, colptr.ctypes.data, None, None, None, None)
    return f"engine rc={rc}" if rc != 0 else (out, colptr, kind)


def _other_format(X: Any, scale: np.ndarray | None = None) -> Any:
    parts = _parts(X)
    if isinstance(parts, str):
        return None
    data, ind, ptr, kind, ik, nnz = parts
    n_major, n_minor = (X.shape if X.format == "csr" else X.shape[::-1])
    if nnz >= 2 ** 31 - 1 or max(X.shape) >= 2 ** 31 - 1:
        return None
    out, minor, mptr = np.empty(nnz, dtype=data.dtype), np.empty(nnz, dtype=ind.dtype), np.empty(n_minor + 1, dtype=ind.dtype)
    flags = ctypes.c_int32(0)
    rc = _hs().shira_prep_sp_to_cols(data.ctypes.data, kind, ind.ctypes.data, ptr.ctypes.data, ik, n_major, n_minor, nnz,
                                     dp._threads(), out.ctypes.data, None, minor.ctypes.data,
                                     None if scale is None else scale.ctypes.data, ctypes.byref(flags), mptr.ctypes.data)
    if rc != 0:
        return None
    if flags.value:
        return "inf"
    cls = sparse.csc_matrix if X.format == "csr" else sparse.csr_matrix
    if not isinstance(X, sparse.spmatrix):
        cls = sparse.csc_array if X.format == "csr" else sparse.csr_array
    return cls((out, minor, mptr), shape=X.shape)


def _plain_sp(est: Any, X: Any) -> bool:
    return (type(X) in (sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array)
            and X.dtype in (np.float64, np.float32) and X.shape[0] >= 1 and X.shape[1] >= 1
            and (est is None or (X.shape[1] == est.__dict__.get("n_features_in_") and "feature_names_in_" not in est.__dict__))
            and not dp.get_config()["array_api_dispatch"])


def _stats(cols: tuple, n: int, what: int, fused: int = 0) -> tuple | str:
    data, colptr, kind = cols
    p = colptr.size - 1
    o = [np.empty(p) for _ in range(5)]
    flags = ctypes.c_int32(0)
    rc = _hs().shira_prep_sp_stats(data.ctypes.data, kind, colptr.ctypes.data, n, p, what, fused, *[a.ctypes.data for a in o],
                                     dp._threads(), ctypes.byref(flags))
    why = dp._why_flags(rc, flags.value)
    return why if why else tuple(o)


def _fused() -> int | None:
    if not _FUSED:
        from sklearn.utils.sparsefuncs import mean_variance_axis

        r = np.random.default_rng(7)
        D = (r.standard_normal((200, 512)) + r.uniform(-4, 4, 512)) * 10.0 ** r.uniform(-3, 3, 512)
        D[r.random(D.shape) < 0.6] = 0.0
        X = sparse.csc_matrix(D)
        want = mean_variance_axis(X, axis=0)
        cols = _columns(X)
        match = []
        for f in (0, 1):
            got = _stats(cols, 200, 2, f)
            match.append(not isinstance(got, str) and got[2].tobytes() == want[0].tobytes() and got[3].tobytes() == want[1].tobytes())
        _FUSED.append(0 if match == [True, False] else 1 if match == [False, True] else None)
    return _FUSED[0]


def _apply(X: Any, s: np.ndarray, copy: bool, mode: int = 0, clip: bool = False, miss: tuple = (1, 0.0), fresh: bool = False) -> tuple:
    parts = _parts(X)
    if isinstance(parts, str):
        return parts, None
    data, ind, ptr, kind, ik, nnz = parts
    n, p = X.shape
    inplace = fresh or not copy
    if inplace and not data.flags.writeable:
        return "copy=False on a read-only matrix", None
    if mode == 0 and bool(np.isnan(s).any()):
        if bool(np.isinf(data).any()):
            return dp._FLAG_WHY[1], None
        out_x = X if inplace else X.copy()
        if out_x.format == "csr":
            out_x.data *= s.take(out_x.indices, mode="clip")
        else:
            out_x.data *= np.repeat(s, np.diff(out_x.indptr))
        if clip:
            np.clip(out_x.data, -1.0, 1.0, out=out_x.data)
        return None, out_x
    out = data if inplace else np.empty(nnz, dtype=data.dtype)
    s = np.ascontiguousarray(s, dtype=np.float64)
    flags = ctypes.c_int32(0)
    by_major = X.format == "csc"
    rc = _hs().shira_prep_sp_apply(data.ctypes.data, kind, ind.ctypes.data, ptr.ctypes.data, ik, p if by_major else n, nnz,
                                     int(by_major), s.ctypes.data, p, mode, int(clip), miss[0], miss[1], out.ctypes.data,
                                     dp._threads(), ctypes.byref(flags))
    why = dp._why_flags(rc, flags.value)
    if why:
        return why, None
    return None, (X if inplace else X._with_data(out, copy=True))


def _scale(est: Any, X: Any, accept: Any, s: Any, copy: bool, validate: bool, clip: bool = False) -> tuple:
    if _plain_sp(est if validate else None, X):
        Xv = X
    else:
        with dp.config_context(assume_finite=True):
            kw = {"accept_sparse": _BOTH, "dtype": dp.FLOAT_DTYPES, "ensure_all_finite": "allow-nan"}
            Xv = dp.validate_data(est, X, reset=False, **kw) if validate else dp.check_array(X, **kw)
    ok_s = s is None or (isinstance(s, np.ndarray) and s.shape == (Xv.shape[1],) and s.dtype.kind == "f")
    if not ok_s:
        return "fitted parameters are not per-column float arrays", None
    if isinstance(accept, str) and Xv.format != accept:
        Xc = None
        if Xv.format in _BOTH and s is not None and not bool(np.isnan(s).any()):
            Xc = _other_format(Xv, np.ascontiguousarray(s, dtype=np.float64))
            if isinstance(Xc, str):
                return dp._FLAG_WHY[1], None
            if Xc is not None:
                return None, Xc
        Xc = _other_format(Xv) if Xv.format in _BOTH else None
        if Xc is None:
            with dp.config_context(assume_finite=True):
                Xc = dp.check_array(X, accept_sparse=accept, dtype=dp.FLOAT_DTYPES, ensure_all_finite="allow-nan")
        Xv = Xc
    if s is None:
        return None, (Xv.copy() if (copy and Xv is X) else Xv)
    return _apply(Xv, s, copy, clip=clip, fresh=Xv is not X)


def maxabs_fit(est: Any, X: Any) -> tuple:
    from sklearn.preprocessing._data import _handle_zeros_in_scale

    first = not hasattr(est, "n_samples_seen_")
    Xv = dp._validated(est, X, reset=first, accept_sparse=_BOTH)
    parts = _parts(Xv)
    if isinstance(parts, str):
        return parts, None
    yes = ctypes.c_int32(0)
    n_major, n_minor = Xv.shape if Xv.format == "csr" else Xv.shape[::-1]
    rc = _hs().shira_prep_sp_canonical(parts[1].ctypes.data, parts[2].ctypes.data, parts[4], n_major, n_minor, parts[5],
                                        dp._threads(), ctypes.byref(yes))
    if rc != 0 or not yes.value:
        return "a sparse matrix with unsorted or duplicate indices", None
    cols = _columns(Xv)
    got = cols if isinstance(cols, str) else _stats(cols, Xv.shape[0], 1)
    if isinstance(got, str):
        return got, None
    mins, maxs = got[0].astype(Xv.dtype, copy=False), got[1].astype(Xv.dtype, copy=False)
    max_abs = np.maximum(np.abs(mins), np.abs(maxs))
    if first:
        est.n_samples_seen_ = Xv.shape[0]
    else:
        max_abs = np.maximum(est.max_abs_, max_abs)
        est.n_samples_seen_ += Xv.shape[0]
    est.max_abs_ = max_abs
    est.scale_ = _handle_zeros_in_scale(max_abs, copy=True)
    return None, est


def maxabs_transform(est: Any, X: Any) -> tuple:
    return _scale(est, X, _BOTH, 1.0 / est.scale_, est.copy, True, clip=bool(getattr(est, "clip", False)))


def maxabs_inverse(est: Any, X: Any) -> tuple:
    return _scale(est, X, _BOTH, est.scale_, est.copy, False)


def std_fit(est: Any, X: Any) -> tuple:
    from sklearn.preprocessing._data import _handle_zeros_in_scale, _is_constant_feature

    first = not hasattr(est, "n_samples_seen_")
    if est.with_mean or not est.with_std or not first:
        return ("sparse X with with_mean=True (stock raises)" if est.with_mean else
                "sparse X with with_std=False" if not est.with_std else "sparse X after the first partial_fit"), None
    fused = _fused()
    if fused is None:
        return "this scikit-learn's sparse variance is not reproduced", None
    Xv = dp._validated(est, X, reset=True, accept_sparse=_BOTH)
    parts = _parts(Xv)
    if not isinstance(parts, str) and Xv.format == "csr" and parts[5] <= _CSR_DIRECT:
        n, p = Xv.shape
        mean, var, seen = np.empty(p), np.empty(p), np.empty(p)
        flags = ctypes.c_int32(0)
        rc = _hs().shira_prep_sp_csr_mean_var(parts[0].ctypes.data, parts[3], parts[1].ctypes.data, parts[2].ctypes.data,
                                              parts[4], n, p, parts[5], fused, mean.ctypes.data, var.ctypes.data,
                                              seen.ctypes.data, ctypes.byref(flags))
        why = dp._why_flags(rc, flags.value)
        if why:
            return why, None
    else:
        cols = _columns(Xv)
        got = cols if isinstance(cols, str) else _stats(cols, Xv.shape[0], 2, fused)
        if isinstance(got, str):
            return got, None
        mean, var, seen = got[2], got[3], got[4]
    if Xv.dtype == np.float32:
        mean, var, seen = mean.astype(np.float32), var.astype(np.float32), seen.astype(np.float32)
    if bool(np.any(var < 0)):
        return "a negative variance (stock warns in its own sqrt)", None
    est.mean_ = mean.astype(np.float64, copy=False)
    est.var_ = var.astype(np.float64, copy=False)
    est.n_samples_seen_ = seen
    if np.max(est.n_samples_seen_) == np.min(est.n_samples_seen_):
        est.n_samples_seen_ = est.n_samples_seen_[0]
    constant_mask = _is_constant_feature(est.var_, est.mean_, est.n_samples_seen_)
    est.scale_ = _handle_zeros_in_scale(np.sqrt(est.var_), copy=False, constant_mask=constant_mask)
    return None, est


def std_transform(est: Any, X: Any, copy: Any = None) -> tuple:
    if est.with_mean:
        return "sparse X with with_mean=True (stock raises)", None
    s = None if est.scale_ is None else 1 / est.scale_
    return _scale(est, X, "csr", s, est.copy if copy is None else copy, True)


def std_inverse(est: Any, X: Any, copy: Any = None) -> tuple:
    if est.with_mean:
        return "sparse X with with_mean=True (stock raises)", None
    return _scale(est, X, "csr", est.scale_, est.copy if copy is None else copy, False)


def robust_fit(est: Any, X: Any) -> tuple:
    from sklearn.preprocessing import RobustScaler

    q_min, q_max = est.quantile_range
    if est.with_centering or not 0 <= q_min <= q_max <= 100:
        return "sparse X with with_centering=True or a quantile_range out of order (stock raises)", None
    Xv = dp._validated(est, X, reset=True, accept_sparse=_BOTH)
    if not est.with_scaling:
        est.center_, est.scale_ = None, None
        return None, est
    cols = _columns(Xv)
    if isinstance(cols, str):
        return cols, None
    data, colptr, _ = cols
    n, p = Xv.shape
    width = int(max(1, min(p, (1 << 26) // n)))
    scales = []
    for j0 in range(0, p, width):
        w = min(width, p - j0)
        block = np.zeros((n, w), dtype=data.dtype, order="F")
        for j in range(w):
            a, b = int(colptr[j0 + j]), int(colptr[j0 + j + 1])
            block[: b - a, j] = data[a:b]
        tmp = RobustScaler(with_centering=False, with_scaling=True, quantile_range=est.quantile_range,
                           unit_variance=est.unit_variance)
        why, _ = dp.robust_fit(tmp, block)
        if why:
            return why, None
        scales.append(tmp.scale_)
    est.center_ = None
    est.scale_ = np.concatenate(scales)
    return None, est


def robust_transform(est: Any, X: Any) -> tuple:
    if est.with_centering:
        return "sparse X with with_centering=True (stock raises)", None
    s = None if not est.with_scaling else 1.0 / est.scale_
    return _scale(est, X, _BOTH, s, est.copy, True)


def robust_inverse(est: Any, X: Any) -> tuple:
    if est.with_centering:
        return "sparse X with with_centering=True (stock raises)", None
    return _scale(est, X, _BOTH, est.scale_ if est.with_scaling else None, est.copy, False)


def _imp_checked(est: Any, X: Any, in_fit: bool) -> tuple:
    mv = est.missing_values
    if est.strategy not in dp._STRATEGY or est.add_indicator:
        return "a callable strategy or add_indicator with sparse X", None, None
    if not (mv is np.nan or isinstance(mv, (int, float))) or isinstance(mv, bool) or mv == 0:
        return "missing_values that is 0 or not a number with sparse X", None, None
    if not in_fit and est._fit_dtype.kind == "O":
        return "fitted on object data", None, None
    fv = est.fill_value
    if est.strategy == "constant" and fv is not None and type(fv) not in (float, int):
        return f"fill_value of type {type(fv).__name__}", None, None
    dtype = None if est.strategy in ("most_frequent", "constant") else dp.FLOAT_DTYPES
    try:
        with dp.config_context(assume_finite=True):
            if not in_fit and _plain_sp(est, X):
                Xv = X
            else:
                Xv = dp.validate_data(est, X, reset=in_fit, accept_sparse=_BOTH, dtype=dtype, ensure_all_finite="allow-nan")
            if not in_fit and Xv.format != "csc":
                Xc = _other_format(Xv) if (Xv.format == "csr" and Xv.dtype.kind == "f") else None
                Xv = Xc if Xc is not None else dp.check_array(X, accept_sparse="csc", dtype=dtype, ensure_all_finite="allow-nan")
    except (ValueError, TypeError) as exc:
        return f"validation: {exc}"[:120], None, None
    parts = _parts(Xv)
    if isinstance(parts, str):
        return parts, None, None
    miss = dp._imp_missing(est, Xv.data)
    if isinstance(miss, str) or miss[1] is None:
        return (miss if isinstance(miss, str) else miss[0]), None, None
    return None, Xv, miss


def imputer_fit(est: Any, X: Any) -> tuple:
    why, Xv, miss = _imp_checked(est, X, in_fit=True)
    if why:
        return why, None
    cols = _columns(Xv)
    if isinstance(cols, str):
        return cols, None
    data, colptr, kind = cols
    n, p = Xv.shape
    stats = np.empty(p)
    flags = ctypes.c_int32(0)
    fill = 0.0 if est.fill_value is None else float(est.fill_value)
    rc = _hs().shira_prep_sp_impute_fit(data.ctypes.data, kind, colptr.ctypes.data, n, p, dp._STRATEGY[est.strategy],
                                          miss[0], miss[1], int(bool(est.keep_empty_features)), fill, stats.ctypes.data,
                                          dp._threads(), ctypes.byref(flags))
    why = dp._why_flags(rc, flags.value)
    if why:
        return why, None
    est._fit_dtype = est._fill_dtype = Xv.dtype
    est.indicator_ = None
    est.statistics_ = stats
    return None, est


def imputer_transform(est: Any, X: Any) -> tuple:
    from sklearn.utils._mask import _get_mask

    why, Xv, miss = _imp_checked(est, X, in_fit=False)
    stats = getattr(est, "statistics_", None)
    if why or not isinstance(stats, np.ndarray) or stats.shape != (Xv.shape[1],) or stats.dtype != np.float64:
        return why or "statistics_ does not match X", None
    fresh = Xv is not X
    try:
        stats = stats.astype(est._fill_dtype, copy=False).astype(np.float64)
    except (ValueError, TypeError):
        return "statistics_ cannot be cast to the fill type", None
    if not est.keep_empty_features:
        invalid = _get_mask(stats, np.nan)
        if bool(invalid.any()):
            valid = np.flatnonzero(np.logical_not(invalid))
            if valid.size == 0 or not dp._sites_ok(("imputer_skip",)):
                return "no column with an observed value in fit", None
            names = np.arange(Xv.shape[1])[invalid]
            names = est.feature_names_in_[names] if hasattr(est, "feature_names_in_") else names
            dp._warn_as_stock("imputer_skip", f"Skipping features without any observed values: {names}. At least one "
                              f"non-missing value is needed for imputation with strategy='{est.strategy}'.", UserWarning)
            Xv, stats, fresh = Xv[:, valid], stats[valid], True
    return _apply(Xv, stats, est.copy, mode=1, miss=miss, fresh=fresh)
