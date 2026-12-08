from __future__ import annotations

import ctypes
import threading
import warnings
from typing import Any

import numpy as np

from . import _lib

SKLEARN_VERSION = "1.8.0"
MODE = 0
MOVED_ROWS = 4
last_stats: dict = {}
_ROWNORM = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p)
_HALFDIST = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
_STATE: dict = {}
_TLS = threading.local()
_INIT = threading.Lock()


def _exact() -> bool:
    from ._sk_dropin_glm import _exact as glm_exact

    return bool(glm_exact())


def _sparse(X: Any) -> bool:
    return hasattr(X, "tocsr") or hasattr(X, "tocsc")


class fit_threads:

    def __init__(self, n: int) -> None:
        assert 1 <= int(n) <= 64
        self.n = int(n)

    def __enter__(self) -> None:
        self.prev = getattr(_TLS, "fit_threads", 0)
        _TLS.fit_threads = self.n

    def __exit__(self, *exc: Any) -> None:
        _TLS.fit_threads = self.prev


def _n_threads() -> int:
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    own = int(getattr(_TLS, "fit_threads", 0) or 0)
    out = own if own > 0 else int(_openmp_effective_n_threads())
    assert out >= 1
    return out


def _capsule_pointer(name: str) -> int:
    import scipy.linalg.cython_blas as cb

    api = ctypes.pythonapi
    api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    cap = cb.__pyx_capi__[name]
    ptr = api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap))
    assert ptr, f"scipy.linalg.cython_blas.{name} has no address"
    return int(ptr)


def _engine() -> dict:
    if not _STATE:
        with _INIT:
            _declare()
    return _STATE


def _declare() -> None:
    if not _STATE:
        h = _lib.lib()
        P, I32, I64, D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
        fn = h.shira_kmeans_lloyd
        fn.argtypes = [I32, P, I64, I32, P, P, P, I32, I32, D, I32, P, _ROWNORM, I32, P, P, P, P]
        fn.restype = ctypes.c_int
        cen = h.shira_kmeans_center
        cen.argtypes, cen.restype = [I32, P, I64, I32, D, P, P, P], ctypes.c_int
        pp = h.shira_kmeans_plusplus
        pp.argtypes, pp.restype = [P, I64, I32, P, P, I32, P, P, I32, P, P], ctypes.c_int
        elk = h.shira_kmeans_elkan
        elk.argtypes, elk.restype = [I32, P, I64, I32, P, P, I32, I32, D, I32, _HALFDIST, P, P, P], ctypes.c_int
        agg = h.shira_agglo_linkage
        agg.argtypes, agg.restype = [P, I64, I32, I32, I32, P], ctypes.c_int
        _STATE.update(lloyd=fn, center=cen, plusplus=pp, elkan=elk, agglo=agg, dgemm=_capsule_pointer("dgemm"),
                      sgemm=_capsule_pointer("sgemm"))


class _RowNorms:

    def __init__(self, p: int, dtype: Any) -> None:
        from sklearn.utils.extmath import row_norms

        self.p, self.dtype, self.row_norms = p, np.dtype(dtype), row_norms
        self.ct = ctypes.c_double if self.dtype == np.float64 else ctypes.c_float
        self.views: dict[tuple[int, int], np.ndarray] = {}
        self.error: BaseException | None = None
        self.cb = _ROWNORM(self._call)

    def _view(self, addr: int, count: int) -> np.ndarray:
        v = self.views.get((addr, count))
        if v is None:
            v = np.frombuffer((self.ct * count).from_address(addr), dtype=self.dtype)
            if len(self.views) < 64:
                self.views[(addr, count)] = v
        return v

    def _call(self, rows: int, m: int, out: int) -> None:
        try:
            c = self._view(rows, m * self.p).reshape(m, self.p)
            self._view(out, m)[:] = self.row_norms(c, squared=True)
        except BaseException as exc:
            self.error = exc


def _center(Xv: np.ndarray, in_place: bool, tol: float) -> tuple[np.ndarray, np.ndarray, Any]:
    eng = _engine()
    n, p = Xv.shape
    Xc = Xv if in_place else np.empty_like(Xv)
    mean = np.empty(p, dtype=Xv.dtype)
    out = ctypes.c_double(0.0)
    rc = eng["center"](int(Xv.dtype == np.float32), Xv.ctypes.data, n, p, float(tol), Xc.ctypes.data, mean.ctypes.data,
                       ctypes.byref(out))
    _lib.check(rc, "shira_kmeans_center")
    return mean, Xc, (0 if tol == 0 else Xv.dtype.type(out.value))


def _plusplus(X: np.ndarray, sw: np.ndarray, xsn: np.ndarray, k: int, random_state: Any,
              n_threads: int) -> np.ndarray | None:
    eng = _engine()
    if X.dtype != np.float64:
        last_stats["init"] = "sklearn"
        return None
    state = random_state.get_state(legacy=True)
    if state[0] != "MT19937":
        return None
    n, p = X.shape
    key = np.ascontiguousarray(state[1], dtype=np.uint32).copy()
    pos = ctypes.c_int32(int(state[2]))
    centers = np.empty((k, p), dtype=X.dtype)
    indices = np.empty(k, dtype=np.int64)
    rc = eng["plusplus"](X.ctypes.data, n, p, sw.ctypes.data, xsn.ctypes.data, k, key.ctypes.data, ctypes.byref(pos),
                         int(n_threads), centers.ctypes.data, indices.ctypes.data)
    last_stats["init"] = "sklearn" if rc == 4 else "shira"
    if rc == 4:
        return None
    _lib.check(rc, "shira_kmeans_plusplus")
    random_state.set_state(("MT19937", key, int(pos.value), state[3], state[4]))
    return centers


def _lloyd(X: np.ndarray, sw: np.ndarray, xsn: np.ndarray, centers: np.ndarray, max_iter: int, tol: float,
           n_threads: int) -> tuple[np.ndarray, float, np.ndarray, int] | str:
    eng = _engine()
    n, p = X.shape
    k = centers.shape[0]
    f32 = X.dtype == np.float32
    assert X.flags.c_contiguous and sw.dtype == X.dtype and xsn.dtype == X.dtype and centers.dtype == X.dtype
    centers = np.ascontiguousarray(centers)
    labels = np.empty(n, dtype=np.int32)
    inertia, n_iter = ctypes.c_double(0.0), ctypes.c_int32(0)
    stats = np.zeros(8, dtype=np.int64)
    rn = _RowNorms(p, X.dtype)
    rc = eng["lloyd"](int(f32), X.ctypes.data, n, p, sw.ctypes.data, xsn.ctypes.data, centers.ctypes.data, k,
                      int(max_iter), float(tol), int(n_threads), eng["sgemm" if f32 else "dgemm"], rn.cb,
                      int(MODE) | (0 if _exact() else MOVED_ROWS),
                      labels.ctypes.data, ctypes.byref(inertia), ctypes.byref(n_iter), stats.ctypes.data)
    if rn.error is not None:
        return f"row norms callback: {rn.error!r}"
    if rc == 1:
        return "an empty cluster (stock relocates it with np.argpartition)"
    if rc == 2:
        return "a cluster weight that is not positive"
    if rc == 3:
        return "row or centre norms above 1e14 (outside the engine's float32 bounds)"
    _lib.check(rc, "shira_kmeans_lloyd")
    last_stats.update(evaluated=int(stats[0]), skipped=int(stats[1]), formula=bool(stats[2]), gemm_chunks=int(stats[3]),
                      strict=bool(stats[4]), blocks=int(stats[5]), moved_rows=bool(stats[7]))
    return labels, float(inertia.value), centers, int(n_iter.value)


def _elkan(X: np.ndarray, sw: np.ndarray, centers: np.ndarray, max_iter: int, tol: float,
           n_threads: int) -> tuple[np.ndarray, float, np.ndarray, int] | str:
    from sklearn.metrics.pairwise import euclidean_distances

    eng = _engine()
    n, p = X.shape
    k = centers.shape[0]
    ct = ctypes.c_double if X.dtype == np.float64 else ctypes.c_float
    err: list = []

    def halfdist(cptr: int, hptr: int, nptr: int) -> None:
        try:
            c = np.frombuffer((ct * (k * p)).from_address(cptr), dtype=X.dtype).reshape(k, p)
            half = euclidean_distances(c) / 2
            np.frombuffer((ct * (k * k)).from_address(hptr), dtype=X.dtype)[:] = half.ravel()
            np.frombuffer((ct * k).from_address(nptr), dtype=X.dtype)[:] = np.partition(np.asarray(half), kth=1,
                                                                                        axis=0)[1]
        except BaseException as exc:
            err.append(exc)

    centers = np.ascontiguousarray(centers)
    labels = np.empty(n, dtype=np.int32)
    inertia, n_iter = ctypes.c_double(0.0), ctypes.c_int32(0)
    rc = eng["elkan"](int(X.dtype == np.float32), X.ctypes.data, n, p, sw.ctypes.data, centers.ctypes.data, k,
                      int(max_iter), float(tol), int(n_threads), _HALFDIST(halfdist), labels.ctypes.data,
                      ctypes.byref(inertia), ctypes.byref(n_iter))
    if err:
        return f"half distances callback: {err[0]!r}"
    if rc == 1:
        return "an empty cluster (stock relocates it with np.argpartition)"
    if rc == 2:
        return "a cluster weight that is not positive"
    _lib.check(rc, "shira_kmeans_elkan")
    return labels, float(inertia.value), centers, int(n_iter.value)


def _kmeans_why_not(est: Any, X: Any) -> str | None:
    import sklearn

    if sklearn.__version__ != SKLEARN_VERSION:
        return f"scikit-learn {sklearn.__version__} (engine reproduces {SKLEARN_VERSION})"
    if _sparse(X):
        return "sparse X"
    if est.verbose:
        return "verbose output"
    if callable(est.init):
        return "callable init"
    if est.algorithm == "elkan" and est.n_clusters == 1:
        return "elkan with one cluster (stock warns and runs lloyd)"
    return None


def fit_kmeans(est: Any, X: Any, y: Any = None, sample_weight: Any = None) -> str | None:
    from sklearn.cluster._k_means_common import _is_same_clustering
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    from sklearn.utils.extmath import row_norms
    from sklearn.utils.validation import (_check_sample_weight, _is_arraylike_not_scalar, check_array,
                                          check_random_state, validate_data)

    est._validate_params()
    why = _kmeans_why_not(est, X)
    if why:
        return why
    Xv = validate_data(est, X, accept_sparse="csr", dtype=[np.float64, np.float32], order="C", copy=est.copy_x,
                       accept_large_sparse=False)
    k = est.n_clusters
    if Xv.shape[0] < k:
        raise ValueError(f"n_samples={Xv.shape[0]} should be >= n_clusters={k}.")
    plus = isinstance(est.init, str) and est.init == "k-means++"
    init = est.init
    init_is_array = _is_arraylike_not_scalar(init)
    n_init = est.n_init
    if n_init == "auto":
        n_init = 1 if (plus or init_is_array) else 10
    if init_is_array and n_init != 1:
        warnings.warn(f"Explicit initial center position passed: performing only one init in {type(est).__name__} "
                      f"instead of n_init={n_init}.", RuntimeWarning, stacklevel=4)
        n_init = 1
    random_state = check_random_state(est.random_state)
    sw = _check_sample_weight(sample_weight, Xv, dtype=Xv.dtype)
    n_threads = _n_threads()
    if init_is_array:
        init = check_array(init, dtype=Xv.dtype, copy=True, order="C")
        est._validate_center_shape(Xv, init)
    X_mean, Xc, tol = _center(Xv, bool(est.copy_x), est.tol)
    if init_is_array:
        init -= X_mean
    xsn = row_norms(Xc, squared=True)
    state0 = random_state.get_state()
    best: tuple | None = None
    for _ in range(n_init):
        try:
            centers_init = _plusplus(Xc, sw, xsn, k, random_state, n_threads) if plus else None
            if centers_init is None:
                centers_init = est._init_centroids(Xc, x_squared_norms=xsn, init=init, random_state=random_state,
                                                   sample_weight=sw)
            if est.algorithm == "elkan":
                run = _elkan(Xc, sw, centers_init, est.max_iter, tol, n_threads)
            else:
                run = _lloyd(Xc, sw, xsn, centers_init, est.max_iter, tol, n_threads)
        except BaseException:
            random_state.set_state(state0)
            raise
        if isinstance(run, str):
            random_state.set_state(state0)
            return run
        labels, inertia, centers, n_iter = run
        if best is None or (inertia < best[1] and not _is_same_clustering(labels, best[0], k)):
            best = (labels, inertia, centers, n_iter)
    assert best is not None
    best_labels, best_inertia, best_centers, best_n_iter = best
    if not est.copy_x:
        Xv -= X_mean
        Xv += X_mean
    best_centers += X_mean
    distinct = int(np.count_nonzero(np.bincount(best_labels, minlength=est.n_clusters)))
    if distinct < est.n_clusters:
        warnings.warn(f"Number of distinct clusters ({distinct}) found smaller than n_clusters ({est.n_clusters}). "
                      "Possibly due to duplicate points in X.", ConvergenceWarning, stacklevel=4)
    est._tol, est._n_init, est._algorithm, est._n_threads = tol, n_init, est.algorithm, n_threads
    est.cluster_centers_ = best_centers
    est._n_features_out = best_centers.shape[0]
    est.labels_ = best_labels
    est.inertia_ = best_inertia
    est.n_iter_ = best_n_iter
    return None


AGGLO_METHODS = {"ward": 0, "complete": 1, "average": 2, "single": 3}
AGGLO_MAX_ROWS = 46000


def _agglo_why_not(est: Any, X: Any) -> str | None:
    import sklearn

    if sklearn.__version__ != SKLEARN_VERSION:
        return f"scikit-learn {sklearn.__version__} (engine reproduces {SKLEARN_VERSION})"
    if _sparse(X):
        return "sparse X"
    if est.connectivity is not None:
        return "connectivity given (sklearn's structured tree builder)"
    if est.metric != "euclidean":
        return f"metric {est.metric!r}"
    if est.memory is not None:
        return "memory (cached tree builder)"
    if est.linkage not in AGGLO_METHODS:
        return f"linkage {est.linkage!r}"
    if (est.n_clusters is None) == (est.distance_threshold is None):
        return "n_clusters and distance_threshold (stock raises its error)"
    if est.distance_threshold is not None and not est.compute_full_tree:
        return "distance_threshold without the full tree (stock raises its error)"
    return None


def fit_agglomerative(est: Any, X: Any, y: Any = None) -> str | None:
    from sklearn.cluster._agglomerative import _hc_cut
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    from sklearn.utils.validation import validate_data

    est._validate_params()
    why = _agglo_why_not(est, X)
    if why:
        return why
    Xv = validate_data(est, X, ensure_min_samples=2)
    n, p = Xv.shape
    if n > AGGLO_MAX_ROWS:
        return f"{n} rows (above {AGGLO_MAX_ROWS})"
    if n == p or Xv.dtype.kind != "f":
        return "square or non-float X (scipy's own input checks)"
    fn = _engine()["agglo"]
    Xd = np.ascontiguousarray(Xv, dtype=np.float64)
    out = np.empty((n - 1, 4), dtype=np.float64)
    _lib.check(fn(Xd.ctypes.data, n, p, AGGLO_METHODS[est.linkage], _n_threads(), out.ctypes.data),
               "shira_agglo_linkage")
    children = out[:, :2].astype(np.intp)
    return_distance = (est.distance_threshold is not None) or est.compute_distances
    if est.distance_threshold is not None:
        n_clusters = int(np.count_nonzero(out[:, 2] >= est.distance_threshold)) + 1
    else:
        n_clusters = est.n_clusters
    labels = _hc_cut(n_clusters, children, n)
    est.children_, est.n_connected_components_, est.n_leaves_ = children, 1, n
    if return_distance:
        est.distances_ = out[:, 2]
    est.n_clusters_ = n_clusters
    est.labels_ = labels
    return None


ROUTES = {"sklearn.cluster": {"KMeans": fit_kmeans, "AgglomerativeClustering": fit_agglomerative}}
