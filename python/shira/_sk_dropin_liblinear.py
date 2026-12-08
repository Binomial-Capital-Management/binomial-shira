from __future__ import annotations

import ctypes
import os
import threading
from typing import Any

import numpy as np

from . import _lib

MAX_THREADS = 6
SOLVERS = (0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13)
_TRON = (0, 2, 11)
_TLS = threading.local()
_LOCK = threading.Lock()
_INIT = threading.RLock()
_INSTALLED = 0
_ARGS_SET = False
_FMODE: dict[int, int | None] = {}
_BLAS: Any = None
_SIG = {"ddot": "d (int *, d *, int *, d *, int *)", "daxpy": "void (int *, d *, d *, int *, d *, int *)",
        "dscal": "void (int *, d *, d *, int *)", "dnrm2": "d (int *, d *, int *)"}
last_stats: dict[str, float] = {}


class StockFitDone(str):

    stock_fit_done = True
    done = True


def _stock() -> Any:
    import sklearn.svm._liblinear as stock

    return stock


def _engine() -> Any:
    global _ARGS_SET
    fn = _lib.lib().shira_liblinear_train
    if not _ARGS_SET:
        with _INIT:
            if not _ARGS_SET:
                P, I, D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_double
                fn.argtypes = [P, I, ctypes.c_int64, I, P, P, I, D, D, D, P, I, I, ctypes.c_uint32, D, P, I, I, P, I, P,
                               I, P, P]
                fn.restype = ctypes.c_int
                _ARGS_SET = True
    return fn


def _blas() -> Any:
    global _BLAS
    if _BLAS is not None:
        return _BLAS
    with _INIT:
        return _blas_locked()


def _blas_locked() -> Any:
    global _BLAS
    if _BLAS is None:
        import scipy.linalg.cython_blas as cb

        api = ctypes.pythonapi
        api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
        api.PyCapsule_GetPointer.restype = ctypes.c_void_p
        api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        ptrs = (ctypes.c_void_p * 4)()
        for k, name in enumerate(("ddot", "daxpy", "dscal", "dnrm2")):
            cap = cb.__pyx_capi__.get(name)
            sig = api.PyCapsule_GetName(cap) if cap is not None else b""
            if sig.decode().replace("__pyx_t_5scipy_6linalg_11cython_blas_d", "d") != _SIG[name]:
                _BLAS = f"scipy BLAS entry point {name} not recognised"
                return _BLAS
            ptrs[k] = api.PyCapsule_GetPointer(cap, sig)
        _BLAS = ptrs
    return _BLAS


def _call(X: np.ndarray, Y: np.ndarray, sw: np.ndarray, solver_type: int, eps: float, bias: float, C: float,
          cw: np.ndarray, max_iter: int, seed: int, epsilon: float, fmode: int, threads: int) -> tuple | None:
    assert X.ndim == 2 and X.flags.c_contiguous and X.dtype in (np.float64, np.float32)
    assert Y.dtype == np.float64 and sw.dtype == np.float64 and cw.dtype == np.float64
    n, p = X.shape
    blas = _blas()
    if isinstance(blas, str):
        return None
    rows = max(int(cw.shape[0]), 2)
    w = np.empty(rows * (p + 1), dtype=np.float64)
    n_iter = np.zeros(rows, dtype=np.intc)
    shape = np.zeros(3, dtype=np.intc)
    stats = np.zeros(8, dtype=np.float64)
    rc = _engine()(X.ctypes.data, int(X.dtype == np.float64), n, p, Y.ctypes.data, sw.ctypes.data, solver_type, eps,
                   bias, C, cw.ctypes.data if cw.size else None, int(cw.shape[0]), max_iter, seed, epsilon, blas,
                   fmode, threads, w.ctypes.data, w.size, n_iter.ctypes.data, n_iter.size, shape.ctypes.data,
                   stats.ctypes.data)
    if rc != 0:
        return None
    nr_class, nr_w, nr_feature = (int(v) for v in shape)
    out = np.empty((nr_w, nr_feature), order="F")
    out.reshape(-1, order="F")[:] = w[:nr_w * nr_feature]
    labels = 1 if nr_class == 2 else nr_class
    it = np.zeros(labels, dtype=np.intc)
    k = 1 if (solver_type == 4 or nr_class == 2) else labels
    it[:k] = n_iter[:k]
    last_stats.update(steps=stats[0], moved=stats[1], passes=stats[2], fun=stats[3], grad=stats[4], hv=stats[5],
                      shrunk=stats[6], resets=stats[7])
    return out, it


def _selfcheck(solver_type: int) -> int | None:
    if solver_type in _FMODE:
        return _FMODE[solver_type]
    with _INIT:
        return _selfcheck_locked(solver_type)


def _selfcheck_locked(solver_type: int) -> int | None:
    if solver_type not in _FMODE:
        rng = np.random.RandomState(20261118 + solver_type)
        n, p = 43, 9
        X = np.ascontiguousarray(rng.standard_normal((n, p)))
        X[3, 2] = 0.0
        sw = np.ascontiguousarray(rng.uniform(0.5, 2.0, n))
        s = X @ rng.standard_normal(p)
        regression = solver_type in (11, 12, 13)
        multi = solver_type == 4
        Y = (s + 0.5 * rng.standard_normal(n)) if regression else (
            np.digitize(s, [-1.0, 1.0]).astype(np.float64) if multi else (s > 0).astype(np.float64))
        Y = np.ascontiguousarray(Y, dtype=np.float64)
        cw = np.empty(0) if regression else np.ascontiguousarray(rng.uniform(0.5, 2.0, 3 if multi else 2))
        args = (solver_type, 1e-3, 1.5, 0.7, cw, 12, 4242, 0.05)
        _stock().set_verbosity_wrap(0)
        ref = _stock().train_wrap(X, Y, False, *args, sw)
        default = int(_lib.lib().shira_liblinear_default_fmode())
        found = None
        for mode in (default, *[m for m in (0, 1, 2) if m != default]):
            got = _call(X, Y, sw, args[0], args[1], args[2], args[3], cw, args[5], args[6], args[7], mode, 1)
            if got is not None and got[0].tobytes() == np.asarray(ref[0]).tobytes() and (
                    got[1][0] == ref[1][0] if multi else np.array_equal(got[1], np.asarray(ref[1]))):
                found = mode
                break
        _FMODE[solver_type] = found
    return _FMODE[solver_type]


class _Ctx:
    def __init__(self, threads: int) -> None:
        self.threads, self.calls, self.reason = threads, 0, None


class _Proxy:

    def __init__(self, stock: Any) -> None:
        self._stock = stock

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stock, name)

    def train_wrap(self, X: Any, Y: Any, is_sparse: Any, solver_type: Any, eps: Any, bias: Any, C: Any,
                   class_weight: Any, max_iter: Any, random_seed: Any, epsilon: Any, sample_weight: Any) -> Any:
        ctx = getattr(_TLS, "ctx", None)
        stock_args = (X, Y, is_sparse, solver_type, eps, bias, C, class_weight, max_iter, random_seed, epsilon,
                      sample_weight)
        if ctx is None:
            return self._stock.train_wrap(*stock_args)
        ctx.calls += 1
        why = _why_not(X, is_sparse, int(solver_type), float(eps), float(C), float(epsilon), int(max_iter))
        got = None
        if why is None:
            got = _call(np.ascontiguousarray(X), np.ascontiguousarray(Y, dtype=np.float64),
                        np.ascontiguousarray(sample_weight, dtype=np.float64), int(solver_type), float(eps),
                        float(bias), float(C), np.ascontiguousarray(class_weight, dtype=np.float64), int(max_iter),
                        int(random_seed), float(epsilon), _FMODE[int(solver_type)], ctx.threads)
            why = None if got is not None else "the engine refused the problem"
        if why is not None:
            ctx.reason = why
            return self._stock.train_wrap(*stock_args)
        return got


def _why_not(X: Any, is_sparse: Any, solver_type: int, eps: float, C: float, epsilon: float,
             max_iter: int) -> str | None:
    if is_sparse or not isinstance(X, np.ndarray) or X.ndim != 2:
        return "sparse X"
    if X.dtype not in (np.float64, np.float32) or X.shape[0] < 1 or X.shape[1] < 1:
        return f"X dtype {X.dtype} or empty X"
    if solver_type not in SOLVERS or not (eps > 0 and C > 0 and epsilon >= 0) or not (0 <= max_iter < 2**31):
        return "parameters liblinear itself rejects"
    if solver_type in _TRON and isinstance(_blas(), str):
        return str(_blas())
    if _selfcheck(solver_type) is None:
        return f"liblinear solver {solver_type}: this scikit-learn build's float steps were not recognised"
    return None


def _install() -> None:
    global _INSTALLED
    import sklearn.svm._base as sb

    with _LOCK:
        if _INSTALLED == 0:
            sb.liblinear = _Proxy(_stock())
        _INSTALLED += 1


def _restore() -> None:
    global _INSTALLED
    import sklearn.svm._base as sb

    with _LOCK:
        _INSTALLED -= 1
        if _INSTALLED == 0:
            sb.liblinear = _stock()


def _threads(est: Any) -> int:
    env = os.environ.get("SHIRA_NUM_THREADS")
    if env:
        return max(-64, min(int(env), 64)) or 1
    nj = getattr(est, "n_jobs", None)
    if nj is not None:
        cpus = os.cpu_count() or 1
        return max(1, min(int(nj) if int(nj) > 0 else cpus + 1 + int(nj), 64))
    if threading.current_thread() is not threading.main_thread():
        return 1
    try:
        from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

        lim = int(_openmp_effective_n_threads())
    except Exception:
        lim = int(os.environ.get("OMP_NUM_THREADS") or (os.cpu_count() or 1))
    return max(1, min(lim, MAX_THREADS))


def fit_liblinear(est: Any, X: Any, y: Any = None, sample_weight: Any = None, **kwargs: Any) -> str | None:
    if hasattr(X, "tocsr") or hasattr(X, "tocsc"):
        return "sparse X"
    if getattr(est, "verbose", 0):
        return "verbose output"
    base = type(est)._shira_base
    ctx = _Ctx(_threads(est))
    _install()
    prev, _TLS.ctx = getattr(_TLS, "ctx", None), ctx
    try:
        base.fit(est, X, y, sample_weight, **kwargs)
    finally:
        _TLS.ctx = prev
        _restore()
    if ctx.reason is not None or ctx.calls == 0:
        return StockFitDone(ctx.reason or "liblinear was not called")
    return None


ROUTES = {"sklearn.svm": {"LinearSVC": fit_liblinear, "LinearSVR": fit_liblinear}}
