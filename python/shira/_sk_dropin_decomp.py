from __future__ import annotations

import ctypes
import os
import sys
import threading
import warnings
from typing import Any

import numpy as np

from . import _lib

_P, _I32, _I64, _D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_SIGS = {
    "shira_decomp_set_blas": ([ctypes.c_char_p, _P], ctypes.c_int),
    "shira_decomp_ready": ([], ctypes.c_int),
    "shira_nmf_nndsvd": ([_P, _I64, _I32, _I32, _P, _I32, _I32, _I32, _P, _P, _P, _P], ctypes.c_int),
    "shira_nmf_fill_zeros": ([_P, _I64, _I32, _P, _I32, _D, _P, _I64, _P, _I64], ctypes.c_int),
    "shira_nmf_random_init": ([_P, _I64, _I32, _I32, _P, _P], ctypes.c_int),
    "shira_nmf_cd": ([_P, _I64, _I32, _I32, _P, _P, _D, _I32, _P, _I32, _P, _I32, _I32, _P, _P, _P], ctypes.c_int),
    "shira_nmf_recon": ([_P, _I64, _I32, _I32, _P, _P, _I32, _P], ctypes.c_int),
    "shira_fastica_fit": ([_P, _I64, _I32, _I32, _I32, _I32, _I32, _D, _I32, _P, _D, _I32, _P, _I32, _P, _P, _P, _P,
                           _P, _P, _P, _P], ctypes.c_int),
    "shira_fastica_transform": ([_P, _I64, _I32, _I32, _P, _P, _I32, _P], ctypes.c_int),
}
_STATE: dict[str, Any] = {}
last_info: dict[str, Any] = {}
blas_route: dict[str, Any] = {}
_NP_SYMS = {"np_dgemm64": ("scipy_dgemm_64_", "dgemm_64_"), "np_dsyrk64": ("scipy_dsyrk_64_", "dsyrk_64_"),
            "np_ddot64": ("scipy_ddot_64_", "ddot_64_"), "np_dgemv64": ("scipy_dgemv_64_", "dgemv_64_")}
_SP_SYMS = ("dgetrf", "dgeqrf", "dorgqr", "dgesdd", "dsyevr", "dgelqf", "dgebrd", "dbdsdc", "dormbr")


def _route(h: ctypes.CDLL) -> None:
    import scipy.linalg

    np_libs = _lib._bundled("numpy", "libscipy_openblas64")
    sp_libs = _lib._bundled("scipy", "libscipy_openblas")
    for name, cands in _NP_SYMS.items():
        hit = next((s for lb in np_libs for s in cands if hasattr(lb, s)), None)
        if hit:
            lb = next(lb for lb in np_libs if hasattr(lb, hit))
            assert h.shira_decomp_set_blas(name.encode(), ctypes.cast(getattr(lb, hit), _P).value) == 0
        blas_route[name] = hit
    for name in _SP_SYMS:
        hit = next((s for lb in sp_libs for s in (f"scipy_{name}_", f"{name}_") if hasattr(lb, s)), None)
        if hit:
            lb = next(lb for lb in sp_libs if hasattr(lb, hit))
            assert h.shira_decomp_set_blas(name.encode(), ctypes.cast(getattr(lb, hit), _P).value) == 0
        blas_route[name] = hit


_INIT = threading.Lock()


def _handle() -> ctypes.CDLL:
    h = _lib.lib()
    if "loops" in _STATE:
        return h
    with _INIT:
        return _handle_locked(h)


def _handle_locked(h: ctypes.CDLL) -> ctypes.CDLL:
    if "ready" not in _STATE:
        for name, (args, res) in _SIGS.items():
            fn = getattr(h, name)
            fn.argtypes, fn.restype = args, res
        if sys.platform.startswith("linux"):
            _route(h)
        _STATE["ready"] = bool(h.shira_decomp_ready())
        _STATE["sweep_fma"] = _sweep_fma()
        _STATE["loops"] = _np_loops()
    return h


_NPY_DOUBLE = 12
_LOOP = ctypes.CFUNCTYPE(None, ctypes.POINTER(_P), ctypes.POINTER(ctypes.c_ssize_t), ctypes.POINTER(ctypes.c_ssize_t), _P)


def _ufunc_loop(uf: Any) -> tuple[int, int] | None:
    base = id(uf)
    nargs = ctypes.c_int.from_address(base + 24).value
    ntypes = ctypes.c_int.from_address(base + 48).value
    name = ctypes.c_char_p.from_address(base + 56).value
    if name != uf.__name__.encode() or nargs != uf.nargs or not 1 <= ntypes <= 64:
        return None
    funcs, data = _P.from_address(base + 32).value, _P.from_address(base + 40).value
    types = (ctypes.c_char * (ntypes * nargs)).from_address(_P.from_address(base + 64).value).raw
    for i in range(ntypes):
        if types[i * nargs:(i + 1) * nargs] == bytes([_NPY_DOUBLE] * nargs):
            return _P.from_address(funcs + 8 * i).value, _P.from_address(data + 8 * i).value or 0
    return None


def _np_loops() -> Any:
    x = np.linspace(-3.0, 3.0, 37)
    out = np.empty_like(x)
    ptrs = []
    for uf, extra in ((np.tanh, None), (np.exp, None), (np.power, 3.0)):
        hit = _ufunc_loop(uf)
        if hit is None:
            return None
        e = np.array([extra if extra is not None else 0.0])
        cells = [x.ctypes.data, out.ctypes.data] if extra is None else [x.ctypes.data, e.ctypes.data, out.ctypes.data]
        steps = [8, 8] if extra is None else [8, 0, 8]
        _LOOP(hit[0])((_P * len(cells))(*cells), (ctypes.c_ssize_t * 1)(x.size),
                      (ctypes.c_ssize_t * len(steps))(*steps), hit[1])
        if not np.array_equal(out, uf(x) if extra is None else uf(x, extra)):
            return None
        ptrs += [hit[0], hit[1]]
    return (_P * 6)(*ptrs)


def _sweep_fma() -> int:
    from sklearn.decomposition._cdnmf_fast import _update_cdnmf_fast

    a = 1.0 + 2.0 ** -30
    W = np.array([[a, 0.0]])
    v = _update_cdnmf_fast(W, np.array([[a, 0.0], [0.0, 1.0]]), np.array([[1.0 + 2.0 ** -29, 0.0]]),
                           np.arange(2, dtype=np.intp))
    assert v in (0.0, 2.0 ** -60), f"unexpected sweep probe value {v!r}"
    return int(v != 0.0)


_TLS = threading.local()


class fit_threads:

    def __init__(self, n: int) -> None:
        assert 1 <= int(n) <= 64
        self.n = int(n)

    def __enter__(self) -> None:
        self.prev = getattr(_TLS, "n", 0)
        _TLS.n = self.n

    def __exit__(self, *exc: Any) -> None:
        _TLS.n = self.prev


def _threads() -> int:
    t = getattr(_TLS, "n", 0)
    if t:
        return int(t)
    v = os.environ.get("SHIRA_DECOMP_THREADS", "")
    return int(v) if v.isdigit() and int(v) >= 1 else 0


def _ck(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} rc={rc}")


class _Rng:

    def __init__(self, random_state: Any) -> None:
        from sklearn.utils import check_random_state

        self.spec = random_state
        self.shared = not isinstance(random_state, (int, np.integer))
        self.saved = check_random_state(random_state).get_state() if self.shared else None

    def get(self) -> Any:
        from sklearn.utils import check_random_state

        return check_random_state(self.spec)

    def restore(self) -> None:
        if self.shared:
            self.get().set_state(self.saved)


def _nmf_why(est: Any, X: Any) -> str | None:
    if hasattr(X, "tocsr") or hasattr(X, "tocsc"):
        return "sparse X"
    if est.solver != "cd":
        return f"solver {est.solver!r} (multiplicative update is not on SHIRA)"
    if est.beta_loss not in (2, "frobenius"):
        return f"beta_loss {est.beta_loss!r}"
    if est.verbose:
        return "verbose output"
    return None


def _nmf_shape_why(X: np.ndarray, k: Any) -> str | None:
    if X.dtype != np.float64:
        return f"{X.dtype} X (float64 only)"
    if not X.flags.c_contiguous:
        return "X is not C-contiguous"
    n, p = X.shape
    if not isinstance(k, (int, np.integer)) or n < 2 or p < 2 or k < 2:
        return f"shape {X.shape} with n_components {k!r}"
    return None


def _nmf_start(est: Any, h: ctypes.CDLL, X: np.ndarray, k: int, rng: _Rng) -> tuple[Any, Any, str | None]:
    n, p = X.shape
    init = est.init
    if init is None:
        init = "nndsvda" if k <= min(n, p) else "random"
    if init != "random" and k > min(n, p):
        return None, None, "n_components > min(n_samples, n_features) (stock raises)"
    if float(X.min()) < 0:
        return None, None, "negative values in X (stock raises)"
    if init == "random":
        g = rng.get()
        H = g.standard_normal(size=(k, p))
        W = g.standard_normal(size=(n, k))
        _ck(h.shira_nmf_random_init(X.ctypes.data, n, p, k, W.ctypes.data, H.ctypes.data), "nmf random init")
        return W, np.ascontiguousarray(H.T), None
    variant = {"nndsvd": 1, "nndsvda": 2, "nndsvdar": 3}[init]
    q0 = np.ascontiguousarray(rng.get().normal(size=(min(n, p), k + 10)))
    W, Ht = np.empty((n, k)), np.empty((p, k))
    avg, nz = _D(0.0), (_I64 * 2)()
    _ck(h.shira_nmf_nndsvd(X.ctypes.data, n, p, k, q0.ctypes.data, k + 10, variant, _threads(), W.ctypes.data,
                           Ht.ctypes.data, ctypes.byref(avg), nz), "nmf nndsvd")
    if variant == 3:
        g = rng.get()
        zw = np.ascontiguousarray(g.standard_normal(size=int(nz[0])))
        zh = np.ascontiguousarray(g.standard_normal(size=int(nz[1])))
        _ck(h.shira_nmf_fill_zeros(W.ctypes.data, n, k, Ht.ctypes.data, p, avg.value, zw.ctypes.data, int(nz[0]),
                                   zh.ctypes.data, int(nz[1])), "nmf nndsvdar fill")
    return W, Ht, None


def _fast_products_default() -> bool:
    v = os.environ.get("SHIRA_NMF_FAST", "")
    if v in ("0", "1"):
        return v == "1"
    if sys.platform == "darwin" and getattr(_TLS, "n", 0):
        return False
    return True


def _fast_ica_default() -> bool:
    v = os.environ.get("SHIRA_ICA_FAST", "")
    if v in ("0", "1"):
        return v == "1"
    if sys.platform == "darwin" and getattr(_TLS, "n", 0):
        return False
    return True


def _exact_mode() -> bool:
    return os.environ.get("SHIRA_XGB_MODE", "").strip().lower() == "ordinary"


def _nmf_cd(est: Any, h: ctypes.CDLL, X: np.ndarray, W: np.ndarray, Ht: np.ndarray, update_H: bool,
            rng: _Rng) -> int:
    n, p = X.shape
    k = W.shape[1]
    reg = np.array(est._compute_regularization(X), dtype=np.float64)
    sweeps = 1 + int(update_H)
    g = rng.get()
    perms = None
    if est.shuffle:
        twin = np.random.RandomState(0)
        twin.set_state(g.get_state())
        perms = np.ascontiguousarray([twin.permutation(k) for _ in range(int(est.max_iter) * sweeps)],
                                     dtype=np.int64)
    n_iter, info, prof = _I32(0), (_I32 * 4)(), (_D * 7)()
    fast = 2 if (update_H and not _exact_mode() and _fast_products_default()) else 0
    last_info["nmf_fast"] = bool(fast)
    _ck(h.shira_nmf_cd(X.ctypes.data, n, p, k, W.ctypes.data, Ht.ctypes.data, float(est.tol), int(est.max_iter),
                       reg.ctypes.data, int(update_H), None if perms is None else perms.ctypes.data,
                       _STATE["sweep_fma"] | fast, _threads(), ctypes.byref(n_iter), info, prof), "nmf cd")
    last_info["nmf_cd"] = tuple(info)
    last_info["nmf_cd_seconds"] = dict(zip(("cert", "-", "hht_xht", "sweep_w", "sum_w", "xtw_wtw", "sweep_h"),
                                           (round(v, 4) for v in prof)))
    if est.shuffle:
        for _ in range(n_iter.value * sweeps):
            g.permutation(k)
    if n_iter.value == est.max_iter and est.tol > 0:
        from sklearn.exceptions import ConvergenceWarning

        warnings.warn("Maximum number of iterations %d reached. Increase it to improve convergence."
                      % est.max_iter, ConvergenceWarning)
    return int(n_iter.value)


def nmf_fit_transform(est: Any, X: Any, y: Any = None, W: Any = None, H: Any = None) -> tuple[str | None, Any]:
    from sklearn import config_context
    from sklearn.utils.validation import check_array, validate_data

    est._validate_params()
    why = _nmf_why(est, X)
    if why:
        return why, None
    h = _handle()
    if not _STATE["ready"]:
        return "numpy / scipy BLAS entry points not found", None
    X = validate_data(est, X, accept_sparse=("csr", "csc"), dtype=[np.float64, np.float32])
    est._check_params(X)
    custom = est.init == "custom"
    rng = _Rng(est.random_state)
    try:
        if custom:
            with config_context(assume_finite=True):
                W, H = est._check_w_h(X, W, H, True)
                k = est._n_components
                why = _nmf_shape_why(X, k)
                if not why and not (isinstance(W, np.ndarray) and W.flags.c_contiguous and W.flags.writeable
                                    and isinstance(H, np.ndarray)):
                    why = "custom W / H are not writable C-contiguous arrays"
                if why:
                    return why, None
                Ht = check_array(H.T, order="C")
        else:
            if W is not None or H is not None:
                return "W / H given without init='custom' (stock warns)", None
            k = X.shape[1] if est._n_components in ("auto", None) else est._n_components
            why = _nmf_shape_why(X, k)
            if why:
                return why, None
            W, Ht, why = _nmf_start(est, h, X, int(k), rng)
            if why:
                rng.restore()
                return why, None
            est._n_components = k
        n_iter = _nmf_cd(est, h, X, W, Ht, True, rng)
        err = _D(0.0)
        _ck(h.shira_nmf_recon(X.ctypes.data, X.shape[0], X.shape[1], W.shape[1], W.ctypes.data, Ht.ctypes.data,
                              _threads(), ctypes.byref(err)), "nmf reconstruction error")
    except (RuntimeError, AssertionError):
        rng.restore()
        raise
    est.reconstruction_err_ = np.float64(err.value)
    est.components_ = Ht.T
    est.n_components_ = est.components_.shape[0]
    est.n_iter_ = n_iter
    return None, W


def nmf_fit(est: Any, X: Any, y: Any = None, **params: Any) -> tuple[str | None, Any]:
    why, _ = nmf_fit_transform(est, X, **params)
    return why, est


def nmf_transform(est: Any, X: Any) -> tuple[str | None, Any]:
    from sklearn import config_context
    from sklearn.utils.validation import check_array, check_is_fitted, validate_data

    check_is_fitted(est)
    why = _nmf_why(est, X)
    if why:
        return why, None
    h = _handle()
    if not _STATE["ready"]:
        return "numpy / scipy BLAS entry points not found", None
    X = validate_data(est, X, accept_sparse=("csr", "csc"), dtype=[np.float64, np.float32], reset=False,
                      ensure_non_negative=True)
    H = est.components_
    why = _nmf_shape_why(X, H.shape[0] if isinstance(H, np.ndarray) and H.ndim == 2 else None)
    if why or H.dtype != np.float64:
        return why or "components_ are not float64", None
    est._check_params(X)
    with config_context(assume_finite=True):
        W, H = est._check_w_h(X, None, H, False)
        Ht = check_array(H.T, order="C")
    rng = _Rng(est.random_state)
    try:
        _nmf_cd(est, h, X, W, Ht, False, rng)
    except (RuntimeError, AssertionError):
        rng.restore()
        raise
    return None, W


_WHITEN = {False: 0, "arbitrary-variance": 1, "unit-variance": 2}
_FUN = {"logcosh": 0, "exp": 1, "cube": 2}


def _ica_fit(est: Any, X: Any, compute_sources: bool) -> tuple[str | None, Any]:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.utils.validation import validate_data

    est._validate_params()
    if hasattr(X, "tocsr") or hasattr(X, "tocsc"):
        return "sparse X (stock raises)", None
    if callable(est.fun):
        return "callable fun", None
    fun_args = {} if est.fun_args is None else est.fun_args
    alpha = fun_args.get("alpha", 1.0)
    if not isinstance(alpha, (int, float)) or not 1 <= alpha <= 2:
        return "fun_args alpha outside [1, 2] (stock raises)", None
    h = _handle()
    if not _STATE["ready"] or _STATE["loops"] is None:
        return "numpy / scipy entry points not found", None
    whiten = _WHITEN[est.whiten]
    Xv = validate_data(est, X, copy=False, dtype=[np.float64, np.float32], ensure_min_samples=2)
    n, p = Xv.shape
    if Xv.dtype != np.float64 or not Xv.flags.c_contiguous:
        return f"{Xv.dtype} X or not C-contiguous (float64 C order only)", None
    k = est.n_components
    notes = []
    if not whiten and k is not None:
        k = None
        notes.append("Ignoring n_components with whiten=False.")
    if k is None:
        k = min(n, p)
    if k > min(n, p):
        k = min(n, p)
        notes.append("n_components is too large: it will be set to %s" % k)
    if n <= p or p < 2 or k < 2 or n * p > 2**31 - 1:
        return f"shape {Xv.shape} with {k} components", None
    rng = _Rng(est.random_state)
    w_init = est.w_init
    if w_init is None:
        w_init = np.asarray(rng.get().normal(size=(k, k)), dtype=np.float64)
    else:
        w_init = np.asarray(w_init)
        if w_init.shape != (k, k) or w_init.dtype != np.float64 or not w_init.flags.c_contiguous:
            return "w_init is not a float64 C-ordered (n_components, n_components) array", None
    mean, K = (np.empty(p), np.empty((k, p))) if whiten else (None, None)
    W, comp, mix_t = np.empty((k, k)), np.empty((k, p)), np.empty((k, p))
    S = np.empty((k, n)) if (compute_sources or whiten == 2) else None
    n_iter, flags = _I32(0), _I32(0)
    fast = (whiten != 0 and est.fun == "logcosh" and est.algorithm == "parallel" and not _exact_mode()
            and _fast_ica_default())
    last_info["fastica_fast"] = bool(fast)
    try:
        _ck(h.shira_fastica_fit(Xv.ctypes.data, n, p, k, whiten, int(est.whiten_solver == "eigh"), _FUN[est.fun],
                                float(alpha), int(est.algorithm == "deflation") | (2 if fast else 0), w_init.ctypes.data,
                                float(est.tol), int(est.max_iter),
                                _STATE["loops"], _threads(), None if mean is None else mean.ctypes.data,
                                None if K is None else K.ctypes.data, W.ctypes.data, comp.ctypes.data,
                                mix_t.ctypes.data, None if S is None else S.ctypes.data, ctypes.byref(n_iter),
                                ctypes.byref(flags)), "fastica fit")
    except (RuntimeError, AssertionError):
        rng.restore()
        raise
    for msg in notes:
        warnings.warn(msg)
    if flags.value & 2:
        warnings.warn("There are some small singular values, using whiten_solver = 'svd' might lead to more "
                      "accurate results.")
    if flags.value & 1:
        warnings.warn("FastICA did not converge. Consider increasing tolerance or the maximum number of "
                      "iterations.", ConvergenceWarning)
    est.n_iter_ = int(n_iter.value)
    last_info["fastica_flags"] = int(flags.value)
    if whiten:
        est.components_, est.mean_, est.whitening_ = comp, mean, K
    else:
        est.components_ = W
    est.mixing_ = mix_t.T
    est._unmixing = W
    return None, (S.T if compute_sources else None)


def ica_fit(est: Any, X: Any, y: Any = None) -> tuple[str | None, Any]:
    why, _ = _ica_fit(est, X, False)
    return why, est


def ica_fit_transform(est: Any, X: Any, y: Any = None) -> tuple[str | None, Any]:
    return _ica_fit(est, X, True)


def ica_transform(est: Any, X: Any, copy: bool = True) -> tuple[str | None, Any]:
    from sklearn.utils.validation import check_is_fitted, validate_data

    check_is_fitted(est)
    if hasattr(X, "tocsr") or hasattr(X, "tocsc"):
        return "sparse X (stock raises)", None
    if est.whiten and not copy:
        return "copy=False (stock centres the caller's array in place)", None
    h = _handle()
    if not _STATE["ready"]:
        return "numpy / scipy entry points not found", None
    Xv = validate_data(est, X, copy=False, dtype=[np.float64, np.float32], reset=False)
    comp = est.components_
    mean = est.mean_ if est.whiten else None
    ok = (Xv.dtype == np.float64 and Xv.flags.c_contiguous and isinstance(comp, np.ndarray) and comp.ndim == 2
          and comp.dtype == np.float64 and comp.flags.c_contiguous and comp.shape[1] == Xv.shape[1]
          and min(Xv.shape[0], Xv.shape[1], comp.shape[0]) >= 2
          and (mean is None or (isinstance(mean, np.ndarray) and mean.dtype == np.float64
                                and mean.shape == (Xv.shape[1],) and mean.flags.c_contiguous)))
    if not ok:
        return "X, components_ or mean_ are not float64 C-ordered arrays of the fitted shape", None
    out = np.empty((Xv.shape[0], comp.shape[0]))
    _ck(h.shira_fastica_transform(Xv.ctypes.data, Xv.shape[0], Xv.shape[1], comp.shape[0],
                                  None if mean is None else mean.ctypes.data, comp.ctypes.data, _threads(),
                                  out.ctypes.data), "fastica transform")
    return None, out


def _not_built(why: str) -> Any:
    def fn(est: Any, *args: Any, **kwargs: Any) -> tuple[str | None, Any]:
        return why, None

    return fn


_MB = _not_built("MiniBatchNMF is not on SHIRA")
ROUTES = {"sklearn.decomposition": {"NMF": {"fit": nmf_fit, "fit_transform": nmf_fit_transform,
                                            "transform": nmf_transform},
                                    "MiniBatchNMF": {"fit": _MB, "fit_transform": _MB, "transform": _MB,
                                                     "partial_fit": _MB},
                                    "FastICA": {"fit": ica_fit, "fit_transform": ica_fit_transform,
                                                "transform": ica_transform}}}
