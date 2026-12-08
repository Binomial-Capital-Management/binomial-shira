from __future__ import annotations

import ctypes
import functools
import importlib
import numbers
import threading
from typing import Any

import numpy as np

from . import _lib

PASS = "<stock method, routed through kneighbors>"
_METRIC = {"euclidean": 0, "manhattan": 1, "chebyshev": 2, "minkowski": 3}
_KIND = {"kd_tree": 0, "ball_tree": 1}
_ALGORITHMS = ("auto", "brute", "kd_tree", "ball_tree")
_P, _I32, _I64, _D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_TREE = [_P, _I64, _I32, _I32, _I32, _D, _P, _P, _P, _I64]
_SIGS = {
    "shira_nbr_set_blas": ([_P, _P], ctypes.c_int),
    "shira_nbr_set_fuse": ([_I32], ctypes.c_int),
    "shira_nbr_set_thread_cap": ([_I32], ctypes.c_int),
    "shira_nbr_fused_shape": ([_I32, _I32, _I32], ctypes.c_int),
    "shira_nbr_brute_knn": ([_P, _I64, _P, _I64, _I32, _I32, _I32, _I32, _D, _I32, _I32, _I32, _I32, _P, _P],
                            ctypes.c_int),
    "shira_nbr_brute_class_proba": ([_P, _I64, _P, _I64, _I32, _I32, _I32, _I32, _D, _I32, _I32, _P, _I32, _P],
                                    ctypes.c_int),
    "shira_nbr_tree_build": ([_P, _I64, _I32, _I32, _I32, _I64, _I32, _D, _P, _P, _P, _P], ctypes.c_int),
    "shira_nbr_tree_knn": (_TREE + [_P, _I64, _I32, _I32, _P, _P], ctypes.c_int),
    "shira_nbr_kdfast_build": ([_P, _I64, _I32, _I32, _I64, _D, _I32, _P, _P, _P, _P], ctypes.c_int),
    "shira_nbr_kdfast_knn": ([_P, _P, _P, _P, _I64, _I32, _I64, _I32, _P, _I64, _I32, _I32, _P, _P, _P], ctypes.c_int),
    "shira_nbr_radius_brute": ([_P, _I64, _P, _I64, _I32, _I32, _I32, _D, _I32, _I32, _I32, _D, _I32, _I32], _P),
    "shira_nbr_radius_tree": (_TREE + [_P, _I64, _D, _I32, _I32, _I32], _P),
    "shira_nbr_radius_total": ([_P], _I64),
    "shira_nbr_radius_fetch": ([_P, _P, _P, _P], ctypes.c_int),
    "shira_nbr_radius_free": ([_P], None),
    "shira_dbscan": ([_P, _I64, _I32, _I32, _D, _I64, _I32, _I32, _D, _I32, _I64, _I32, _I32, _I32, _I32, _P, _P],
                     ctypes.c_int),
    "shira_nbr_set_sgemm": ([_P], ctypes.c_int),
    "shira_nbr_fast_knn": ([_P, _I64, _P, _I64, _I32, _I32, _I32, _I32, _P, _P], ctypes.c_int),
    "shira_nbr_fast_stats": ([_P], ctypes.c_int),
    "shira_nbr_fast_block": ([], ctypes.c_int),
    "shira_nbr_fast_gemm_check": ([_I32, _I32, _I32, ctypes.c_uint64, _P], ctypes.c_int),
}
_LOCK = threading.Lock()
_CHECK_LOCK = threading.RLock()
_DONE: set[str] = set()
_CAP = threading.local()
_STATE: dict[str, Any] = {"lib": None, "brute": None, "tree_query": None, "tree_build": None, "fuse": None,
                          "kd_fast": None, "dbscan": None, "dbscan_brute": None,
                          "fast": None}
last_stats: dict = {}
FAST_TOTALS = {"calls": 0, "pairs": 0, "rechecked": 0, "direct": 0}
_STATS_KEYS = ("pairs", "rechecked", "direct", "broken", "s_prep", "s_sgemm", "s_screen", "s_recheck")
_FAST_MAX_K = 62


class engine_threads:

    def __init__(self, n: int) -> None:
        assert 1 <= int(n) <= 64
        self.n = int(n)

    def __enter__(self) -> None:
        self.prev = getattr(_CAP, "n", 0)
        _CAP.n = self.n
        self._set(self.n)

    def __exit__(self, *exc: Any) -> None:
        _CAP.n = self.prev
        self._set(self.prev)

    @staticmethod
    def _set(n: int) -> None:
        try:
            h = _engine()
        except _Stock:
            return
        assert h.shira_nbr_set_thread_cap(int(n)) == 0


class _Stock(Exception):
    pass


def _capsule_pointer(capsule: Any) -> int:
    api = ctypes.pythonapi
    api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ptr = api.PyCapsule_GetPointer(capsule, api.PyCapsule_GetName(capsule))
    assert ptr, "scipy.linalg.cython_blas capsule without a pointer"
    return int(ptr)


def _engine() -> ctypes.CDLL:
    if _STATE["lib"] is not None:
        return _STATE["lib"]
    with _LOCK:
        if _STATE["lib"] is None:
            handle = _lib.lib()
            if not hasattr(handle, "shira_nbr_brute_knn"):
                raise _Stock("this libshira has no neighbour engine")
            for name, (args, res) in _SIGS.items():
                fn = getattr(handle, name)
                fn.argtypes, fn.restype = args, res
            import scipy.linalg.cython_blas as cb

            capi = cb.__pyx_capi__
            assert handle.shira_nbr_set_blas(_capsule_pointer(capi["ddot"]), _capsule_pointer(capi["dgemm"])) == 0
            assert handle.shira_nbr_set_sgemm(_capsule_pointer(capi["sgemm"])) == 0
            _STATE["lib"] = handle
    return _STATE["lib"]


def _check_data(p: int = 3, n: int = 5000, dup: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(20261118 + p)
    X = rng.randn(n, p)
    keep = n - n // dup
    X[keep:] = X[rng.randint(0, keep, n - keep)]
    Q = np.vstack([rng.randn(96, p), X[:32]])
    return np.ascontiguousarray(X), np.ascontiguousarray(Q)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_same(u, v) for u, v in zip(a, b))
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype == object:
        return a.shape == b.shape and all(_same(u, v) for u, v in zip(a, b))
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _tree_checks(handle: ctypes.CDLL, X: np.ndarray, Q: np.ndarray) -> tuple[bool, bool]:
    from sklearn.neighbors import BallTree, KDTree

    query_ok = build_ok = True
    cases = (("euclidean", {}), ("manhattan", {}), ("chebyshev", {}), ("minkowski", {"p": 3.0}))
    for cls, method in ((KDTree, "kd_tree"), (BallTree, "ball_tree")):
        for name, kw in cases:
            stock = cls(X, 30, metric=name, **kw)
            mid, p = _METRIC[name], float(kw.get("p", {"euclidean": 2, "manhattan": 1, "chebyshev": np.inf}.get(name, 0)))
            r = float(np.median(stock.query(Q[:16], 8)[0][:, -1]))
            ind, dist = stock.query_radius(Q, r, return_distance=True, sort_results=True)
            query_ok &= _same(stock.query(Q, 5), _tree_knn(handle, stock, mid, p, method, Q, 5, 1, True))
            query_ok &= _same((dist, ind), _tree_radius(handle, stock, mid, p, method, Q, r, True, True, 1))
            build_ok &= _same(stock.get_arrays(), _build_tree(handle, X, method, 30, name, kw).get_arrays())
    return bool(query_ok), bool(build_ok)


_PART_OF = {"fuse": "trees", "tree_query": "trees", "tree_build": "trees", "brute": "brute", "kd_fast": "kd_fast",
            "dbscan": "dbscan", "dbscan_brute": "dbscan_brute", "fast": "fast"}


def _state(key: str) -> Any:
    part = _PART_OF[key]
    if part not in _DONE:
        with _CHECK_LOCK:
            if part not in _DONE:
                _run_part(part, _engine())
    return _STATE[key]


def _run_part(part: str, handle: ctypes.CDLL) -> None:
    if part == "trees":
        X, Q = _check_data(11, 5000)
        query_ok = build_ok = False
        modes = (8, 1, 0, 4, 16, 2) if _fuse_default() else (0, 1, 8, 4, 16, 2)
        for mode in modes:
            assert handle.shira_nbr_set_fuse(mode) == 0
            query_ok, build_ok = _tree_checks(handle, X, Q)
            if query_ok and build_ok:
                _STATE["fuse"] = mode
                break
        _STATE["tree_query"] = "" if query_ok else "first-use check: tree queries differ from this scikit-learn build"
        _STATE["tree_build"] = "" if build_ok else "first-use check: tree construction differs from this scikit-learn build"
    elif part == "brute":
        from sklearn.metrics._pairwise_distances_reduction import ArgKmin

        brute_ok = True
        Xb, Qb = _check_data(9, 700)
        for dt in (np.float64, np.float32):
            A, B = np.ascontiguousarray(Qb, dtype=dt), np.ascontiguousarray(Xb, dtype=dt)
            ref = ArgKmin.compute(X=A, Y=B, k=5, metric="euclidean", strategy="auto", return_distance=True)
            brute_ok &= _same(ref, _brute_knn(handle, A, B, 5, 0, 2.0, 0, True))
        _STATE["brute"] = "" if brute_ok else "first-use check: brute-force reduction differs from this scikit-learn build"
    elif part == "kd_fast":
        trees_ok = not _state("tree_query") and not _state("tree_build")
        fast_ok = trees_ok and _fast_checks(handle)
        _STATE["kd_fast"] = "" if fast_ok else "first-use check: fast KD index differs from this scikit-learn build"
    elif part == "fast":
        why = _fast_check(handle)
        _STATE["fast"] = "" if not why else f"first-use check: fast path ({why})"
    elif part == "dbscan_brute":
        ok = not _state("brute") and _dbscan_brute_check(handle)
        _STATE["dbscan_brute"] = "" if ok else "first-use check: brute DBSCAN differs from this scikit-learn build"
    else:
        assert part == "dbscan", part
        ok = not _state("tree_query") and not _state("tree_build") and not _state("brute") and _dbscan_check(handle)
        _STATE["dbscan"] = "" if ok else "first-use check: DBSCAN differs from this scikit-learn build"
    _DONE.add(part)


def _fast_checks(handle: ctypes.CDLL) -> bool:
    from sklearn.neighbors import KDTree

    ok = True
    for p in (3, 11):
        X, Q = _check_data(p, 5000, 40)
        stock = KDTree(X, 30)
        kd = _fast_index(handle, X, 30, 1)
        if kd is None:
            return False
        ok &= _same(stock.get_arrays()[2:], (kd.nodes, kd.bounds))
        rdist, idx, n_cert = _fast_knn(handle, kd, lambda: stock, Q, 5, 1, sample=False)
        ok &= _same(stock.query(Q, 5), (np.sqrt(rdist), idx)) and 0 < n_cert < Q.shape[0]
    return bool(ok)


def _direct_knn_ref(X: np.ndarray, Q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    acc = np.zeros((Q.shape[0], X.shape[0]))
    for c in range(X.shape[1]):
        t = Q[:, c][:, None] - X[:, c][None, :]
        acc += t * t
    order = np.lexsort((np.broadcast_to(np.arange(X.shape[0]), acc.shape), acc), axis=1)[:, :k]
    return np.take_along_axis(acc, order, axis=1), order


def _fast_check(handle: ctypes.CDLL) -> str:
    worst = ctypes.c_double(0.0)
    tb = int(handle.shira_nbr_fast_block())
    for d, m, n in ((3, 256, tb), (16, 256, tb), (16, 37, 129), (64, 256, 300), (301, 19, 256)):
        if handle.shira_nbr_fast_gemm_check(d, m, n, 20261128 + d, ctypes.addressof(worst)) != 0:
            return "sgemm check did not run"
        if not worst.value <= 1.0:
            return f"sgemm error {worst.value:.3g} x the bound at d={d} {m}x{n}"
    for p, n, nq in ((16, 3000, 64), (16, 3000, 3000), (5, 2600, 300)):
        X, Q = _check_data(p, n, 3)
        Q = np.ascontiguousarray(np.vstack([Q, X[:nq]])[:nq])
        dist = np.empty((nq, 5))
        idx = np.empty((nq, 5), dtype=np.intp)
        for threads in (1, 6):
            rc = handle.shira_nbr_fast_knn(Q.ctypes.data, nq, X.ctypes.data, n, p, 5, threads, 0, dist.ctypes.data,
                                           idx.ctypes.data)
            if rc != 0:
                return f"fast kNN rc={rc}"
            rd, ri = _direct_knn_ref(X, Q, 5)
            if not (_same(rd, dist) and _same(ri, idx)):
                return f"fast kNN differs from the direct definition (p={p}, {nq} queries, {threads} threads)"
    return _fast_dbscan_check(handle)


def _fast_dbscan_check(handle: ctypes.CDLL) -> str:
    from sklearn.cluster._dbscan_inner import dbscan_inner

    X, _ = _check_data(16, 1500, 3)
    acc = np.zeros((X.shape[0], X.shape[0]))
    for c in range(X.shape[1]):
        t = X[:, c][:, None] - X[:, c][None, :]
        acc += t * t
    for q in (0.02, 0.2):
        eps = float(np.sqrt(np.quantile(acc[acc > 0], q)))
        hoods = np.empty(X.shape[0], dtype=object)
        for i in range(X.shape[0]):
            hoods[i] = np.flatnonzero(acc[i] <= eps * eps).astype(np.intp)
        core = np.asarray([len(h) >= 5 for h in hoods], dtype=np.uint8)
        ref = np.full(X.shape[0], -1, dtype=np.intp)
        dbscan_inner(core, hoods, ref)
        for threads in (1, 6):
            labels = np.empty(X.shape[0], dtype=np.intp)
            got = np.empty(X.shape[0], dtype=np.uint8)
            rc = handle.shira_dbscan(X.ctypes.data, X.shape[0], X.shape[1], 0, eps, 5, 3, 0, 2.0, 30, 1, _chunk(), 0,
                                     threads, 1, labels.ctypes.data, got.ctypes.data)
            if rc != 0:
                return f"fast DBSCAN rc={rc}"
            if not (_same(ref, labels) and _same(core, got)):
                return f"fast DBSCAN differs from the direct definition (eps quantile {q}, {threads} threads)"
    return ""


def _fast_on() -> bool:
    import os

    return os.environ.get("SHIRA_XGB_MODE", "").strip().lower() != "ordinary"


def _fast_record(handle: ctypes.CDLL) -> None:
    raw = (ctypes.c_int64 * 8)()
    assert handle.shira_nbr_fast_stats(ctypes.addressof(raw)) == 0
    vals = [int(v) for v in raw]
    last_stats.clear()
    last_stats.update({k: (v / 1e9 if k.startswith("s_") else v) for k, v in zip(_STATS_KEYS, vals)})
    with _LOCK:
        FAST_TOTALS["calls"] += 1
        FAST_TOTALS["pairs"] += vals[0]
        FAST_TOTALS["rechecked"] += vals[1]
        FAST_TOTALS["direct"] += vals[2]


def _fast_knn_brute(handle: ctypes.CDLL, X: np.ndarray, Y: np.ndarray, k: int, return_distance: bool) -> Any:
    if not _fast_on() or X.dtype != np.float64 or Y.dtype != np.float64 or _state("fast"):
        return None
    dist = np.empty((X.shape[0], k), dtype=np.float64)
    idx = np.empty((X.shape[0], k), dtype=np.intp)
    with _blas_one():
        rc = handle.shira_nbr_fast_knn(X.ctypes.data, X.shape[0], Y.ctypes.data, Y.shape[0], X.shape[1], k,
                                       _eff_threads(), int(return_distance), dist.ctypes.data, idx.ctypes.data)
    if rc == 1:
        return None
    if rc == 2:
        import logging

        _STATE["fast"] = "running check: a re-checked row was outside the proven margin"
        logging.getLogger("shira.sklearn").warning("shira.sklearn: fast neighbour path off (%s)", _STATE["fast"])
        return None
    if rc != 0:
        raise _Stock(f"engine: fast k-neighbours rc={rc}")
    _fast_record(handle)
    return (dist, idx) if return_distance else idx


def _fast_dbscan(handle: ctypes.CDLL, Xc: np.ndarray, eps: float, min_samples: int) -> Any:
    if not _fast_on() or Xc.dtype != np.float64 or _state("fast"):
        return None
    n, d = Xc.shape
    labels = np.empty(n, dtype=np.intp)
    core = np.empty(n, dtype=np.uint8)
    with _blas_one():
        rc = handle.shira_dbscan(Xc.ctypes.data, n, d, 0, float(eps), int(min_samples), 3, 0, 2.0, 30, 1, _chunk(), 0,
                                 _eff_threads(), 1, labels.ctypes.data, core.ctypes.data)
    if rc == 1:
        return None
    if rc == 2:
        import logging

        _STATE["fast"] = "running check: a re-checked row was outside the proven margin"
        logging.getLogger("shira.sklearn").warning("shira.sklearn: fast neighbour path off (%s)", _STATE["fast"])
        return None
    if rc != 0:
        raise _Stock(f"engine: fast DBSCAN rc={rc}")
    _fast_record(handle)
    return labels, core


def _dbscan_check(handle: ctypes.CDLL) -> bool:
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import KDTree

    ok = True
    for p, n in ((3, 4000), (9, 1500)):
        X, _ = _check_data(p, n)
        eps = float(np.median(KDTree(X).query(X[:64], 8)[0][:, -1]))
        ref = DBSCAN(eps=eps).fit(X)
        labels, core = _dbscan(handle, X, eps, 5, "kd_tree", "euclidean", 2.0, 30, 1)
        ok &= _same(ref.labels_, labels) and _same(ref.core_sample_indices_, np.where(core)[0])
    return bool(ok)


def _dbscan_brute_check(handle: ctypes.CDLL) -> bool:
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors

    X, _ = _check_data(16, 1500)
    eps = float(np.median(NearestNeighbors(n_neighbors=8, algorithm="brute").fit(X).kneighbors(X[:64])[0][:, -1]))
    ref = DBSCAN(eps=eps, algorithm="brute").fit(X)
    labels, core = _dbscan(handle, X, eps, 5, "brute", "euclidean", 2.0, 30, 1)
    return bool(_same(ref.labels_, labels) and _same(ref.core_sample_indices_, np.where(core)[0]))


def _fuse_default() -> bool:
    import platform

    return platform.machine().lower() in ("arm64", "aarch64")


def _eff_threads() -> int:
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    return max(1, int(_openmp_effective_n_threads()))


def _tree_threads(n_jobs: Any) -> int:
    from joblib import effective_n_jobs
    from joblib.parallel import get_active_backend

    if n_jobs is not None:
        return max(1, int(effective_n_jobs(n_jobs)))
    backend, _ = get_active_backend()
    if int(getattr(backend, "nesting_level", 0) or 0) > 0 or effective_n_jobs(None) != 1:
        return max(1, int(effective_n_jobs(None)))
    return _eff_threads()


def _chunk() -> int:
    import sklearn

    return int(sklearn.get_config().get("pairwise_dist_chunk_size", 256))


def _blas_one() -> Any:
    from sklearn.utils.parallel import _get_threadpool_controller

    return _get_threadpool_controller().limit(limits=1, user_api="blas")


def _brute_knn(handle: ctypes.CDLL, X: np.ndarray, Y: np.ndarray, k: int, metric: int, p: float, strategy: int,
               return_distance: bool) -> Any:
    assert X.dtype == Y.dtype and X.flags.c_contiguous and Y.flags.c_contiguous and X.shape[1] == Y.shape[1]
    dist = np.empty((X.shape[0], k), dtype=np.float64)
    idx = np.empty((X.shape[0], k), dtype=np.intp)
    with _blas_one():
        rc = handle.shira_nbr_brute_knn(X.ctypes.data, X.shape[0], Y.ctypes.data, Y.shape[0], X.shape[1],
                                        int(X.dtype == np.float32), k, metric, p, _chunk(), strategy, _eff_threads(),
                                        int(return_distance), dist.ctypes.data, idx.ctypes.data)
    if rc != 0:
        raise _Stock(f"engine: brute k-neighbours rc={rc}")
    return (dist, idx) if return_distance else idx


def _tree_args(tree: Any, metric: int, p: float, method: str) -> tuple:
    data, idx, nodes, bounds = tree.get_arrays()
    assert data.dtype == np.float64 and idx.dtype == np.intp and nodes.dtype.itemsize == 32
    keep = (data, idx, nodes, bounds)
    return keep, [data.ctypes.data, data.shape[0], data.shape[1], _KIND[method], metric, p, idx.ctypes.data,
                  nodes.ctypes.data, bounds.ctypes.data, nodes.shape[0]]


def _tree_knn_raw(handle: ctypes.CDLL, tree: Any, metric: int, p: float, method: str, Q: np.ndarray, k: int,
                  threads: int) -> tuple[np.ndarray, np.ndarray]:
    keep, args = _tree_args(tree, metric, p, method)
    rdist = np.empty((Q.shape[0], k), dtype=np.float64)
    idx = np.empty((Q.shape[0], k), dtype=np.intp)
    rc = handle.shira_nbr_tree_knn(*args, Q.ctypes.data, Q.shape[0], k, threads, rdist.ctypes.data, idx.ctypes.data)
    if rc != 0:
        raise _Stock(f"engine: tree k-neighbours rc={rc}")
    del keep
    return rdist, idx


def _tree_knn(handle: ctypes.CDLL, tree: Any, metric: int, p: float, method: str, Q: np.ndarray, k: int,
              threads: int, return_distance: bool) -> Any:
    rdist, idx = _tree_knn_raw(handle, tree, metric, p, method, Q, k, threads)
    if not return_distance:
        return idx
    return tree.__getstate__()[11].rdist_to_dist(rdist), idx


class _FastKD:

    def __init__(self, X: Any, data: np.ndarray, perm: np.ndarray, nodes: np.ndarray, bounds: np.ndarray,
                 cols: np.ndarray) -> None:
        self.X, self.data, self.perm, self.nodes, self.bounds, self.cols = X, data, perm, nodes, bounds, cols


def _fast_index(handle: ctypes.CDLL, X: np.ndarray, leaf_size: int, threads: int) -> _FastKD | None:
    from sklearn.neighbors._kd_tree import NodeData
    from sklearn.utils import check_array

    data = check_array(X, dtype=np.float64, order="C")
    n, d = data.shape
    _, n_nodes = _n_nodes(n, leaf_size)
    perm = np.empty(n, dtype=np.intp)
    nodes = np.zeros(n_nodes, dtype=NodeData)
    bounds = np.zeros((2, n_nodes, d), dtype=np.float64)
    cols = np.empty((d, n), dtype=np.float64)
    rc = handle.shira_nbr_kdfast_build(data.ctypes.data, n, d, int(leaf_size), n_nodes, 2.0, threads,
                                       perm.ctypes.data, nodes.ctypes.data, bounds.ctypes.data, cols.ctypes.data)
    if rc == 1:
        return None
    if rc != 0:
        raise _Stock(f"engine: fast KD build rc={rc}")
    return _FastKD(X, data, perm, nodes, bounds, cols)


def _fast_knn(handle: ctypes.CDLL, kd: _FastKD, tree: Any, Q: np.ndarray, k: int, threads: int,
              sample: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
    nq = Q.shape[0]
    rdist = np.empty((nq, k), dtype=np.float64)
    idx = np.empty((nq, k), dtype=np.intp)
    cert = np.zeros(nq, dtype=np.uint8)
    n, d = kd.data.shape

    def run(lo: int, hi: int) -> None:
        rc = handle.shira_nbr_kdfast_knn(kd.perm.ctypes.data, kd.nodes.ctypes.data, kd.bounds.ctypes.data,
                                         kd.cols.ctypes.data, n, d, kd.nodes.shape[0], int(_state("fuse")),
                                         Q[lo:hi].ctypes.data, hi - lo, k, threads, rdist[lo:hi].ctypes.data,
                                         idx[lo:hi].ctypes.data, cert[lo:hi].ctypes.data)
        if rc != 0:
            raise _Stock(f"engine: fast KD query rc={rc}")

    head = min(nq, 256) if sample else nq
    run(0, head)
    if head < nq and int(cert[:head].sum()) * 4 >= head * 3:
        run(head, nq)
    redo = np.flatnonzero(cert == 0)
    if redo.size:
        r2, i2 = _tree_knn_raw(handle, tree(), 0, 2.0, "kd_tree", np.ascontiguousarray(Q[redo]), k, threads)
        rdist[redo], idx[redo] = r2, i2
    return rdist, idx, int(nq - redo.size)


def _dbscan(handle: ctypes.CDLL, Xc: np.ndarray, eps: float, min_samples: int, method: str, name: str, p: float,
            leaf_size: int, tree_threads: int) -> tuple[np.ndarray, np.ndarray]:
    n, d = Xc.shape
    labels = np.empty(n, dtype=np.intp)
    core = np.empty(n, dtype=np.uint8)
    with _blas_one():
        rc = handle.shira_dbscan(Xc.ctypes.data, n, d, int(Xc.dtype == np.float32), float(eps), int(min_samples),
                                 ("brute", "kd_tree", "ball_tree").index(method), _METRIC[name], p, int(leaf_size),
                                 _n_nodes(n, int(leaf_size))[1], _chunk(), 0, _eff_threads(), tree_threads,
                                 labels.ctypes.data, core.ctypes.data)
    if rc != 0:
        raise _Stock(f"engine: DBSCAN rc={rc}")
    return labels, core


class _PendingTree:

    def __init__(self, X: np.ndarray, leaf_size: int) -> None:
        self.X, self.leaf_size = X, int(leaf_size)

    def build(self) -> Any:
        return _build_tree(_engine(), self.X, "kd_tree", self.leaf_size, "euclidean", {})


class _LazyTree:

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        if obj is None:
            return self
        try:
            value = obj.__dict__["_tree"]
        except KeyError:
            raise AttributeError(f"'{type(obj).__name__}' object has no attribute '_tree'") from None
        if isinstance(value, _PendingTree):
            value = value.build()
            obj.__dict__["_tree"] = value
        return value

    def __set__(self, obj: Any, value: Any) -> None:
        obj.__dict__["_tree"] = value

    def __delete__(self, obj: Any) -> None:
        del obj.__dict__["_tree"]


def _ragged(handle: ctypes.CDLL, res: Any, n: int, want_dist: bool) -> Any:
    if not res:
        raise _Stock("engine: radius query failed")
    try:
        total = int(handle.shira_nbr_radius_total(res))
        ptr = np.empty(n + 1, dtype=np.int64)
        idx = np.empty(total, dtype=np.intp)
        dist = np.empty(total, dtype=np.float64) if want_dist else None
        assert handle.shira_nbr_radius_fetch(res, ptr.ctypes.data, idx.ctypes.data, _lib.ptr(dist)) == 0
    finally:
        handle.shira_nbr_radius_free(res)
    return ptr, idx, dist


def _rows(ptr: np.ndarray, flat: np.ndarray) -> np.ndarray:
    out = np.empty(ptr.shape[0] - 1, dtype=object)
    bounds = ptr.tolist()
    for i in range(out.shape[0]):
        out[i] = flat[bounds[i]:bounds[i + 1]]
    return out


def _tree_radius(handle: ctypes.CDLL, tree: Any, metric: int, p: float, method: str, Q: np.ndarray, radius: float,
                 return_distance: bool, sort: bool, threads: int) -> Any:
    keep, args = _tree_args(tree, metric, p, method)
    res = handle.shira_nbr_radius_tree(*args, Q.ctypes.data, Q.shape[0], float(radius), int(return_distance),
                                       int(sort), threads)
    ptr, idx, dist = _ragged(handle, res, Q.shape[0], return_distance)
    del keep
    return (_rows(ptr, dist), _rows(ptr, idx)) if return_distance else _rows(ptr, idx)


def _brute_radius(handle: ctypes.CDLL, X: np.ndarray, Y: np.ndarray, metric: int, p: float, radius: float,
                  return_distance: bool, sort: bool) -> Any:
    with _blas_one():
        res = handle.shira_nbr_radius_brute(X.ctypes.data, X.shape[0], Y.ctypes.data, Y.shape[0], X.shape[1],
                                            int(X.dtype == np.float32), metric, p, _chunk(), 0, _eff_threads(),
                                            float(radius), int(return_distance), int(sort))
    ptr, idx, dist = _ragged(handle, res, X.shape[0], return_distance)
    return (_rows(ptr, dist), _rows(ptr, idx)) if return_distance else _rows(ptr, idx)


def _n_nodes(n: int, leaf_size: int) -> tuple[int, int]:
    n_levels = int(np.log2(max(1.0, (n - 1) / leaf_size)) + 1)
    return n_levels, (2 ** n_levels) - 1


def _build_tree(handle: ctypes.CDLL, X: np.ndarray, method: str, leaf_size: int, metric_name: str, params: dict) -> Any:
    from sklearn.metrics import DistanceMetric
    from sklearn.neighbors import BallTree, KDTree
    from sklearn.neighbors._kd_tree import NodeData
    from sklearn.utils import check_array

    cls = KDTree if method == "kd_tree" else BallTree
    data = check_array(X, dtype=np.float64, order="C")
    metric = DistanceMetric.get_metric(metric_name, dtype=np.float64, **params)
    kind = type(metric).__name__
    ids = {"EuclideanDistance64": (0, 2.0), "ManhattanDistance64": (1, 1.0), "ChebyshevDistance64": (2, np.inf)}
    mid, p = ids.get(kind, (3, float(params.get("p", 2.0))))
    n, d = data.shape
    n_levels, n_nodes = _n_nodes(n, leaf_size)
    idx = np.empty(n, dtype=np.intp)
    nodes = np.zeros(n_nodes, dtype=NodeData)
    bounds = np.zeros((2 if method == "kd_tree" else 1, n_nodes, d), dtype=np.float64)
    calls = ctypes.c_int64(0)
    rc = handle.shira_nbr_tree_build(data.ctypes.data, n, d, _KIND[method], leaf_size, n_nodes, mid, p,
                                     idx.ctypes.data, nodes.ctypes.data, bounds.ctypes.data, ctypes.addressof(calls))
    if rc != 0:
        raise _Stock(f"engine: tree build rc={rc}")
    tree = cls.__new__(cls)
    tree.__setstate__((data, idx, nodes, bounds, int(leaf_size), n_levels, n_nodes, 0, 0, 0, int(calls.value), metric,
                       None))
    return tree


def _metric_of(est: Any) -> tuple[int, float] | str:
    name, params = est.effective_metric_, est.effective_metric_params_
    if not isinstance(name, str) or name not in _METRIC:
        return f"metric {name!r}"
    if name != "minkowski":
        return (_METRIC[name], {"euclidean": 2.0, "manhattan": 1.0, "chebyshev": float("inf")}[name]) if not params \
            else f"metric parameters {sorted(params)}"
    p = params.get("p")
    if params.get("w") is not None or set(params) - {"p", "w"}:
        return "weighted Minkowski metric"
    if not isinstance(p, numbers.Real) or not (1 <= p < float("inf")):
        return f"Minkowski p={p!r}"
    return 3, float(p)


def _why_not_params(est: Any) -> str | None:
    if not isinstance(est.metric, str) or est.metric not in _METRIC:
        return f"metric {est.metric!r}"
    if est.metric_params:
        return "metric_params"
    if est.algorithm not in _ALGORITHMS:
        return f"algorithm {est.algorithm!r}"
    if est.metric == "minkowski" and not (isinstance(est.p, numbers.Real) and est.p >= 1):
        return f"Minkowski p={est.p!r}"
    return None


def _why_not_fitted(est: Any) -> str | None:
    if not hasattr(est, "_fit_method") or not hasattr(est, "effective_metric_"):
        return PASS
    if est._fit_method not in ("brute", "kd_tree", "ball_tree"):
        return f"fit method {est._fit_method!r}"
    fx = est._fit_X
    if not isinstance(fx, np.ndarray) or fx.dtype not in (np.float32, np.float64) or not fx.flags.c_contiguous:
        return "fitted data is sparse or not float32 / float64"
    if est.metric == "precomputed":
        return "precomputed distances"
    m = _metric_of(est)
    if isinstance(m, str):
        return m
    _engine()
    if est._fit_method != "brute" and _state("tree_query"):
        return _state("tree_query")
    if est._fit_method == "brute" and _state("brute"):
        return _state("brute")
    return None


def _query(est: Any, X: Any) -> np.ndarray | str:
    from scipy.sparse import issparse
    from sklearn.utils.validation import validate_data

    if X is None:
        return est._fit_X
    if issparse(X):
        return "sparse X"
    X = validate_data(est, X, ensure_all_finite=True, accept_sparse="csr", reset=False, order="C")
    if X.dtype not in (np.float32, np.float64):
        return f"query dtype {X.dtype}"
    return X


def nn_fit(self: Any, stock: Any, *args: Any, **kwargs: Any) -> tuple:
    from scipy.sparse import issparse
    from sklearn.neighbors import BallTree, KDTree
    from sklearn.neighbors._base import NeighborsBase

    X = args[0] if args else kwargs.get("X")
    self.__dict__.pop("_shira_kd", None)
    why = _why_not_params(self)
    if why is None and (issparse(X) or isinstance(X, (KDTree, BallTree, NeighborsBase))):
        why = "sparse X or a fitted tree / estimator as X"
    if why:
        return why, None
    handle = _engine()
    algorithm = self.algorithm
    self.algorithm = "brute"
    try:
        stock(self, *args, **kwargs)
    finally:
        self.algorithm = algorithm
    method = algorithm
    if method == "auto":
        small = self.n_neighbors is not None and self.n_neighbors >= self._fit_X.shape[0] // 2
        method = "brute" if self._fit_X.shape[1] > 15 or small else "kd_tree"
    if method == "brute":
        return None, self
    m = _metric_of(self)
    if isinstance(m, str) or _state("tree_build"):
        return (m if isinstance(m, str) else _state("tree_build")), None
    kd = None
    if method == "kd_tree" and m[0] == 0 and not _state("kd_fast"):
        kd = _fast_index(handle, self._fit_X, self.leaf_size, _tree_threads(self.n_jobs))
    if kd is not None:
        self._shira_kd = kd
        self._tree = _PendingTree(self._fit_X, self.leaf_size)
    else:
        self._tree = _build_tree(handle, self._fit_X, method, self.leaf_size, self.effective_metric_,
                                 self.effective_metric_params_)
    self._fit_method = method
    return None, self


def _k_of(self: Any, n_neighbors: Any, query_is_train: bool) -> int | None:
    k = self.n_neighbors if n_neighbors is None else n_neighbors
    if not isinstance(k, numbers.Integral) or isinstance(k, bool) or k <= 0:
        return None
    k = int(k) + int(query_is_train)
    return k if k <= self.n_samples_fit_ else None


def nn_kneighbors(self: Any, stock: Any, X: Any = None, n_neighbors: Any = None, return_distance: Any = True) -> tuple:
    from sklearn.metrics._pairwise_distances_reduction import ArgKmin
    from sklearn.utils import check_array

    why = _why_not_fitted(self)
    if why:
        return why, None
    handle = _engine()
    k = _k_of(self, n_neighbors, X is None)
    if k is None:
        return PASS, None
    Q = _query(self, X)
    if isinstance(Q, str):
        return Q, None
    metric, p = _metric_of(self)
    want = bool(return_distance)
    if self._fit_method == "brute":
        if not ArgKmin.is_usable_for(Q, self._fit_X, self.effective_metric_):
            return "pairwise reduction not usable (query and fitted dtype differ)", None
        res = _fast_knn_brute(handle, Q, self._fit_X, k, want) if metric == 0 else None
        if res is None:
            res = _brute_knn(handle, Q, self._fit_X, k, metric, p, 0, want)
    else:
        Qt = check_array(Q, dtype=np.float64, order="C")
        kd = self.__dict__.get("_shira_kd")
        if kd is not None and kd.X is self._fit_X and self._fit_method == "kd_tree" and k <= _FAST_MAX_K:
            rdist, ind, _ = _fast_knn(handle, kd, lambda: self._tree, Qt, k, _tree_threads(self.n_jobs))
            res = (np.sqrt(rdist), ind) if want else ind
        else:
            res = _tree_knn(handle, self._tree, metric, p, self._fit_method, Qt, k, _tree_threads(self.n_jobs), want)
    if X is not None:
        return None, res
    neigh_dist, neigh_ind = res if want else (None, res)
    n_queries = Q.shape[0]
    sample_mask = neigh_ind != np.arange(n_queries)[:, None]
    dup_gr_nbrs = np.all(sample_mask, axis=1)
    sample_mask[:, 0][dup_gr_nbrs] = False
    neigh_ind = np.reshape(neigh_ind[sample_mask], (n_queries, k - 1))
    if want:
        return None, (np.reshape(neigh_dist[sample_mask], (n_queries, k - 1)), neigh_ind)
    return None, neigh_ind


def nn_radius_neighbors(self: Any, stock: Any, X: Any = None, radius: Any = None, return_distance: Any = True,
                        sort_results: Any = False) -> tuple:
    from sklearn.metrics._pairwise_distances_reduction import RadiusNeighbors
    from sklearn.utils import check_array

    why = _why_not_fitted(self)
    if why:
        return why, None
    if sort_results and not return_distance:
        return PASS, None
    handle = _engine()
    r = self.radius if radius is None else radius
    if not isinstance(r, numbers.Real) or isinstance(r, bool) or not r >= 0:
        return PASS, None
    Q = _query(self, X)
    if isinstance(Q, str):
        return Q, None
    metric, p = _metric_of(self)
    want, sort = bool(return_distance), bool(sort_results)
    if self._fit_method == "brute":
        if not RadiusNeighbors.is_usable_for(Q, self._fit_X, self.effective_metric_):
            return "pairwise reduction not usable (query and fitted dtype differ)", None
        res = _brute_radius(handle, Q, self._fit_X, metric, p, float(r), want, sort)
    else:
        Qt = check_array(Q, dtype=np.float64, order="C")
        res = _tree_radius(handle, self._tree, metric, p, self._fit_method, Qt, float(r), want, sort,
                           _tree_threads(self.n_jobs))
    if X is not None:
        return None, res
    neigh_dist, neigh_ind = res if want else (None, res)
    for ind, ind_neighbor in enumerate(neigh_ind):
        mask = ind_neighbor != ind
        neigh_ind[ind] = ind_neighbor[mask]
        if want:
            neigh_dist[ind] = neigh_dist[ind][mask]
    return None, ((neigh_dist, neigh_ind) if want else neigh_ind)


def clf_predict_proba(self: Any, stock: Any, X: Any) -> tuple:
    from sklearn.metrics._pairwise_distances_reduction import ArgKminClassMode
    from sklearn.utils.validation import validate_data

    if _why_not_fitted(self) or self.weights != "uniform" or self._fit_method != "brute" or self.outputs_2d_:
        return PASS, None
    if self.metric not in ("manhattan", "chebyshev", "minkowski") or self.metric_params or X is None:
        return PASS, None
    if self.metric == "minkowski" and not (isinstance(self.p, numbers.Real) and 1 <= self.p < float("inf")):
        return PASS, None
    if self.metric == "minkowski" and self.p == 2:
        return PASS, None
    if hasattr(X, "tocsr"):
        return PASS, None
    handle = _engine()
    Q = validate_data(self, X, accept_sparse="csr", reset=False, order="C")
    if not ArgKminClassMode.is_usable_for(Q, self._fit_X, self.metric):
        return PASS, None
    k = int(self.n_neighbors)
    if k > self.n_samples_fit_ or self._y.dtype != np.intp:
        return PASS, None
    labels = np.ascontiguousarray(self._y)
    proba = np.empty((Q.shape[0], len(self.classes_)), dtype=np.float64)
    with _blas_one():
        rc = handle.shira_nbr_brute_class_proba(Q.ctypes.data, Q.shape[0], self._fit_X.ctypes.data,
                                                self._fit_X.shape[0], Q.shape[1], int(Q.dtype == np.float32), k,
                                                _METRIC[self.metric], float(self.p if self.metric == "minkowski" else 0),
                                                _chunk(), _eff_threads(), labels.ctypes.data, proba.shape[1],
                                                proba.ctypes.data)
    if rc != 0:
        raise _Stock(f"engine: class-mode reduction rc={rc}")
    return None, proba


def dbscan_fit(self: Any, stock: Any, X: Any, y: Any = None, sample_weight: Any = None) -> tuple:
    from scipy.sparse import issparse
    from sklearn.metrics._pairwise_distances_reduction import RadiusNeighbors
    from sklearn.utils.validation import validate_data

    why = _why_not_params(self) or (sample_weight is not None and "sample_weight") or (issparse(X) and "sparse X")
    if not why and self.metric == "minkowski" and self.p is None:
        why = "Minkowski p=None"
    if why:
        return why, None
    self._validate_params()
    handle = _engine()
    X = validate_data(self, X, accept_sparse="csr")
    if X.dtype not in (np.float32, np.float64):
        return f"X dtype {X.dtype}", None
    name = self.metric
    if name == "minkowski":
        name = {1: "manhattan", 2: "euclidean", float("inf"): "chebyshev"}.get(self.p, "minkowski")
    p = {"euclidean": 2.0, "manhattan": 1.0, "chebyshev": float("inf")}.get(name) or float(self.p)
    n, d = X.shape
    method = self.algorithm
    if method == "auto":
        method = "brute" if d > 15 or 5 >= n // 2 else "kd_tree"
    Xc = np.ascontiguousarray(X)
    got = _fast_dbscan(handle, Xc, self.eps, self.min_samples) if method == "brute" and name == "euclidean" else None
    if got is not None:
        labels, core = got
        self.core_sample_indices_ = np.where(core)[0]
        self.labels_ = labels
        self.components_ = X[self.core_sample_indices_].copy() if len(self.core_sample_indices_) else np.empty((0, d))
        return None, self
    bad = _state("dbscan_brute") if method == "brute" else (_state("dbscan") or _state("tree_query") or _state("tree_build"))
    if bad or (method == "brute" and not RadiusNeighbors.is_usable_for(Xc, Xc, name)):
        return bad or "pairwise reduction not usable", None
    labels, core = _dbscan(handle, Xc, self.eps, self.min_samples, method, name, p, self.leaf_size,
                           _tree_threads(self.n_jobs))
    self.core_sample_indices_ = np.where(core)[0]
    self.labels_ = labels
    self.components_ = X[self.core_sample_indices_].copy() if len(self.core_sample_indices_) else np.empty((0, d))
    return None, self


_KNN = {"fit": nn_fit, "kneighbors": nn_kneighbors}
ROUTES = {"sklearn.neighbors": {"NearestNeighbors": {**_KNN, "radius_neighbors": nn_radius_neighbors},
                                "KNeighborsRegressor": _KNN,
                                "KNeighborsClassifier": {**_KNN, "predict_proba": clf_predict_proba}},
          "sklearn.cluster": {"DBSCAN": {"fit": dbscan_fit}}}


def _wrap(base: Any, name: str, fn: Any, record: Any) -> Any:
    stock = getattr(base, name)

    @functools.wraps(stock)
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            why, out = fn(self, stock, *args, **kwargs)
        except _Stock as exc:
            why, out = str(exc), None
        if why is None:
            record("shira", base.__name__)
            return out
        out = stock(self, *args, **kwargs)
        if why is not PASS:
            record("sklearn", base.__name__, why)
        return out

    return method


def _getstate(base: Any) -> Any:
    def __getstate__(self: Any) -> dict:
        if "_tree" in self.__dict__:
            _ = self._tree
        state = base.__getstate__(self)
        state.pop("_shira_kd", None)
        return state

    return __getstate__


def install(namespace: dict, classes: dict, record: Any) -> None:
    for module, table in ROUTES.items():
        for name, methods in table.items():
            base = getattr(importlib.import_module(module), name)
            body = {"__module__": namespace["__name__"], "__doc__": base.__doc__, "_shira_base": base,
                    "_shira_kind": "methods"}
            body.update({m: _wrap(base, m, fn, record) for m, fn in methods.items()})
            if module == "sklearn.neighbors":
                body["_tree"] = _LazyTree()
                body["__getstate__"] = _getstate(base)
            cls = type(name, (base,), body)
            namespace[name] = cls
            classes[name] = (module, base, cls)
    assert all(n in namespace for t in ROUTES.values() for n in t)
