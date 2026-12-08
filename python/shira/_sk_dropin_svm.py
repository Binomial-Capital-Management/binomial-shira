from __future__ import annotations

import ctypes
import functools
import os
import threading
from typing import Any, Callable

import numpy as np

from . import _lib

KERNELS = ("linear", "poly", "rbf", "sigmoid")
IMPL = ("c_svc", "nu_svc", "one_class", "epsilon_svr", "nu_svr")
last_method_backend: dict[str, str] = {}
_TLS = threading.local()
_READY: list[Any] = []
_READY_LOCK = threading.Lock()
_P, _I32, _I64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64


def _ddot_pointer() -> int:
    import scipy.linalg.cython_blas as cb

    cap = cb.__pyx_capi__["ddot"]
    api = ctypes.pythonapi
    api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ptr = api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap))
    assert ptr, "scipy.linalg.cython_blas exports no ddot"
    return int(ptr)


def _engine() -> Any:
    if _READY:
        return _READY[0]
    with _READY_LOCK:
        if not _READY:
            _declare()
    assert len(_READY) == 1
    return _READY[0]


def _declare() -> None:
    h = _lib.lib()
    h.shira_svm_set_ddot.argtypes, h.shira_svm_set_ddot.restype = [_P], ctypes.c_int
    h.shira_svm_fit.argtypes = [_P, _I64, _I32, _P, _P, _P, _P, _P, ctypes.POINTER(_P), _P]
    h.shira_svm_fit.restype = ctypes.c_int
    h.shira_svm_fit_copy.argtypes, h.shira_svm_fit_copy.restype = [_P] * 9, ctypes.c_int
    h.shira_svm_fit_free.argtypes, h.shira_svm_fit_free.restype = [_P], None
    h.shira_svm_predict.argtypes = [_P, _I64, _I32, _P, _I64, _P, _I32, _P, _P, _P, _P, _P, _P, _I32, _P]
    h.shira_svm_predict.restype = ctypes.c_int
    h.shira_svm_dot_mode.argtypes, h.shira_svm_dot_mode.restype = [_I32], ctypes.c_int
    h.shira_svm_exp_mode.argtypes, h.shira_svm_exp_mode.restype = [], ctypes.c_int
    assert h.shira_svm_set_ddot(_ddot_pointer()) == 0
    _READY.append(h)


class fit_threads:

    def __init__(self, n: int) -> None:
        assert 1 <= int(n) <= 64
        self.n = int(n)

    def __enter__(self) -> None:
        self.prev = getattr(_TLS, "fit_threads", 0)
        _TLS.fit_threads = self.n

    def __exit__(self, *exc: Any) -> None:
        _TLS.fit_threads = self.prev


def _threads() -> int:
    own = int(getattr(_TLS, "fit_threads", 0) or 0)
    if own > 0:
        return own
    for key in ("SHIRA_SVM_THREADS", "OMP_NUM_THREADS"):
        val = os.environ.get(key, "")
        if val.isdigit() and int(val) > 0:
            return int(val)
    return 0


def _c64(a: Any, ndim: int) -> bool:
    return isinstance(a, np.ndarray) and a.dtype == np.float64 and a.ndim == ndim and a.flags.c_contiguous


def _params(est: Any, svm_type: int, kernel: str, probability: int, max_iter: int, seed: int,
            n_weight: int) -> tuple[np.ndarray, np.ndarray]:
    ip = np.array([svm_type, KERNELS.index(kernel), int(est.degree), int(est.shrinking), probability, max_iter,
                   seed, n_weight, _threads(), 0], dtype=np.int32)
    dp = np.array([est._gamma, est.coef0, est.tol, est.C, est.nu, est.epsilon, est.cache_size], dtype=np.float64)
    assert ip.shape == (10,) and dp.shape == (7,)
    return ip, dp


def _why_not(est: Any, kernel: Any) -> str | None:
    if callable(est.kernel):
        return "callable kernel"
    if kernel not in KERNELS:
        return f"kernel={kernel!r}"
    if est.verbose:
        return "verbose=True (libsvm prints its progress)"
    return None


def _fit_engine(est: Any, X: Any, y: Any, sample_weight: Any, svm_type: int, kernel: str, seed: int) -> Any:
    cw = getattr(est, "class_weight_", np.empty(0))
    if not (_c64(X, 2) and _c64(y, 1) and _c64(sample_weight, 1) and _c64(cw, 1)) or X.shape[0] < 1 or X.shape[1] < 1:
        return "arrays are not C-contiguous float64"
    n, p = X.shape
    if y.shape[0] != n or sample_weight.shape[0] not in (0, n):
        return "array lengths differ"
    w = np.ones(n, dtype=np.float64) if sample_weight.shape[0] == 0 else sample_weight
    ip, dp = _params(est, svm_type, kernel, int(est.probability), int(est.max_iter), int(seed), int(cw.shape[0]))
    eng, handle, info = _engine(), _P(), np.zeros(3, dtype=np.int32)
    rc = eng.shira_svm_fit(X.ctypes.data, n, p, y.ctypes.data, w.ctypes.data, ip.ctypes.data, dp.ctypes.data,
                           cw.ctypes.data if cw.size else None, ctypes.byref(handle), info.ctypes.data)
    if rc != 0:
        return "libsvm's parameter check refuses the call" if rc == 1 else f"engine rc {rc}"
    try:
        l, nr, status = int(info[0]), int(info[1]), int(info[2])
        m = nr * (nr - 1) // 2
        support, sv = np.empty(l, dtype=np.int32), np.empty((l, p), dtype=np.float64)
        n_class_sv = np.empty(nr if svm_type < 2 else 2, dtype=np.int32)
        sv_coef, intercept = np.empty((nr - 1, l), dtype=np.float64), np.empty(m, dtype=np.float64)
        n_iter = np.empty(max(1, m), dtype=np.intc)
        prob = int(est.probability) != 0
        probA = np.empty((m if svm_type < 2 else 1) if prob else 0, dtype=np.float64)
        probB = np.empty(m if (prob and svm_type < 2) else 0, dtype=np.float64)
        rc = eng.shira_svm_fit_copy(handle, support.ctypes.data, sv.ctypes.data, n_class_sv.ctypes.data,
                                    sv_coef.ctypes.data, intercept.ctypes.data, probA.ctypes.data,
                                    probB.ctypes.data, n_iter.ctypes.data)
        assert rc == 0, f"shira_svm_fit_copy rc {rc}"
    finally:
        eng.shira_svm_fit_free(handle)
    return support, sv, n_class_sv, sv_coef, intercept, probA, probB, status, n_iter


def _predict_engine(est: Any, X: Any, what: int) -> Any:
    kernel = est.kernel
    if callable(kernel) or kernel not in KERNELS or getattr(est, "_impl", None) not in IMPL:
        return None
    sv, coef, icpt, nsv = est.support_vectors_, est._dual_coef_, est._intercept_, est._n_support
    pa, pb = est._probA, est._probB
    ok = _c64(X, 2) and _c64(sv, 2) and _c64(coef, 2) and _c64(icpt, 1) and _c64(pa, 1) and _c64(pb, 1)
    ok = ok and isinstance(nsv, np.ndarray) and nsv.dtype == np.int32 and nsv.ndim == 1 and nsv.flags.c_contiguous
    if not ok or sv.shape[0] == 0 or X.shape[1] != sv.shape[1] or coef.shape[1] != sv.shape[0]:
        return None
    svm_type, nr = IMPL.index(est._impl), int(nsv.shape[0])
    m = nr * (nr - 1) // 2
    if nr < 2 or coef.shape[0] != nr - 1 or icpt.shape[0] != m:
        return None
    if what == 2 and (svm_type > 1 or pa.shape[0] != m or pb.shape[0] != m):
        return None
    ip, dp = _params(est, svm_type, kernel, int(what == 2), 0, -1, 0)
    n = X.shape[0]
    out = np.empty(n if what == 0 else (n, (1 if svm_type > 1 else m) if what == 1 else nr), dtype=np.float64)
    rc = _engine().shira_svm_predict(X.ctypes.data, n, X.shape[1], sv.ctypes.data, sv.shape[0], nsv.ctypes.data,
                                     nr, coef.ctypes.data, icpt.ctypes.data, pa.ctypes.data if pa.size else None,
                                     pb.ctypes.data if pb.size else None, ip.ctypes.data, dp.ctypes.data, what,
                                     out.ctypes.data)
    return out if rc == 0 else None


def build(base: Any, record: Callable[..., None]) -> dict[str, Any]:
    name = base.__name__

    @functools.wraps(base.fit)
    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        note: dict[str, Any] = {"backend": None, "why": None}
        prev, _TLS.note = getattr(_TLS, "note", None), note
        try:
            base.fit(self, *args, **kwargs)
        finally:
            _TLS.note = prev
        on_shira = note["backend"] == "shira"
        record("shira" if on_shira else "sklearn", name, None if on_shira else (note["why"] or "sparse X"))
        return self

    def _dense_fit(self: Any, X: Any, y: Any, sample_weight: Any, solver_type: int, kernel: Any,
                   random_seed: int) -> None:
        note = getattr(_TLS, "note", None) or {}
        res = _why_not(self, kernel) or _fit_engine(self, X, y, sample_weight, solver_type, kernel, random_seed)
        if isinstance(res, str):
            note["backend"], note["why"] = "sklearn", res
            return base._dense_fit(self, X, y, sample_weight, solver_type, kernel, random_seed)
        (self.support_, self.support_vectors_, self._n_support, self.dual_coef_, self.intercept_, self._probA,
         self._probB, self.fit_status_, self._num_iter) = res
        note["backend"] = "shira"
        self._warn_from_fit_status()
        return None

    def _output(method: str, what: int) -> Callable[..., Any]:
        stock = getattr(base, method)

        @functools.wraps(stock)
        def run(self: Any, X: Any) -> Any:
            Xc = X
            if what == 1:
                from sklearn.utils import check_array

                Xc = check_array(X, dtype=np.float64, order="C", accept_large_sparse=False)
            out = _predict_engine(self, Xc, what)
            last_method_backend[method] = "sklearn" if out is None else "shira"
            return stock(self, X) if out is None else out

        return run

    ns = {"fit": fit, "_dense_fit": _dense_fit, "_dense_predict": _output("_dense_predict", 0),
          "_dense_decision_function": _output("_dense_decision_function", 1)}
    if hasattr(base, "_dense_predict_proba"):
        ns["_dense_predict_proba"] = _output("_dense_predict_proba", 2)
    return ns


ROUTES = {"sklearn.svm": {n: build for n in ("SVC", "SVR", "NuSVC", "NuSVR", "OneClassSVM")}}
