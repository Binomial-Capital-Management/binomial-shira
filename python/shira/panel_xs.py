from __future__ import annotations

import ctypes

import numpy as np

from ._lib import check, lib

_P, _I32, _I64, _D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_OPS = {"rank": 0, "gauss": 1, "winsor": 2}
_DONE: list[bool] = []


def _l() -> ctypes.CDLL:
    h = lib()
    if not _DONE:
        h.shira_panel_xs.argtypes = [_P, _I32, _I64, _I64, _I64, _P, _I32, _I32, _D, _D, _I32, _I32, _P, _I64]
        h.shira_panel_xs.restype = ctypes.c_int
        _DONE.append(True)
    return h


def xs(X: np.ndarray, starts: np.ndarray, op: str, lo: float = 0.01, hi: float = 0.99, threads: int | None = None,
       dtype: type = np.float32) -> np.ndarray:
    assert op in _OPS, f"op must be one of {sorted(_OPS)}"
    assert X.ndim == 2 and X.dtype in (np.float32, np.float64) and X.shape[0] > 0 and X.shape[1] > 0
    assert X.flags.c_contiguous, "X must be C-contiguous (rows x columns)"
    st = np.ascontiguousarray(starts, dtype=np.int64)
    assert st.ndim == 1 and st.size >= 2 and int(st[0]) == 0 and int(st[-1]) == X.shape[0], "starts must cover the rows"
    assert op != "winsor" or 0.0 <= float(lo) <= float(hi) <= 1.0, "winsor needs 0 <= lo <= hi <= 1"
    if threads is None:
        from . import _threads
        budget = _threads.env_budget()
        threads = min(budget, _threads.performance_cores() or budget)
    out = np.empty(X.shape, dtype=np.dtype(dtype))
    assert out.dtype in (np.float32, np.float64)
    check(_l().shira_panel_xs(X.ctypes.data, 1 if X.dtype == np.float32 else 0, X.shape[0], X.shape[1], X.strides[0],
                              st.ctypes.data, st.size - 1, _OPS[op], float(lo), float(hi),
                              1 if out.dtype == np.float32 else 0, int(threads), out.ctypes.data, out.strides[0]),
          "shira_panel_xs")
    return out


_PRE = {None: 0, "log": 1, "log1p": 2, "signed_log": 3}
_GN_DONE: list[bool] = []


def group_norm(X: np.ndarray, order: np.ndarray | None, starts: np.ndarray, cols, *, parent_starts: np.ndarray | None = None,
               use_parent: np.ndarray | None = None, pre: str | None = None, log_eps: float = 1e-20,
               clip: tuple[float, float] | None = None, clip_min_n: int = 1, z: bool = True, min_n: int = 5,
               threads: int | None = None, out: np.ndarray | None = None) -> np.ndarray:
    assert isinstance(X, np.ndarray) and X.ndim == 2 and X.dtype == np.float32 and X.flags.c_contiguous
    assert out is not None or X.flags.writeable
    assert out is None or (isinstance(out, np.ndarray) and out.shape == X.shape and out.dtype == np.float32
                           and out.flags.c_contiguous and out.flags.writeable)
    assert pre in _PRE, f"pre must be one of {list(_PRE)}"
    st = np.ascontiguousarray(starts, dtype=np.int64)
    assert st.ndim == 1 and st.size >= 2
    od = None if order is None else np.ascontiguousarray(order, dtype=np.int64)
    assert od is None or (od.ndim == 1 and od.size >= int(st[-1]))
    cl = np.ascontiguousarray(cols, dtype=np.int32)
    assert cl.ndim == 1 and cl.size >= 1
    ps = None if parent_starts is None else np.ascontiguousarray(parent_starts, dtype=np.int64)
    up = None if use_parent is None else np.ascontiguousarray(use_parent, dtype=np.uint8)
    assert up is None or (ps is not None and up.size == st.size - 1), "use_parent: one byte per segment, with parent_starts"
    assert clip is None or 0.0 <= float(clip[0]) <= float(clip[1]) <= 1.0
    if threads is None:
        from . import _threads
        budget = _threads.env_budget()
        threads = min(budget, _threads.performance_cores() or budget)
    h = lib()
    if not _GN_DONE:
        h.shira_xs_group_norm_to.argtypes = [_P, _I64, _I64, _I64, _P, _I64, _P, _I32, _P, _P, _I64, _P, _I64, _P, _I32, _D,
                                             _I32, _D, _D, _I64, _I32, _I64, _I32]
        h.shira_xs_group_norm_to.restype = ctypes.c_int
        _GN_DONE.append(True)
    q = clip if clip is not None else (0.0, 1.0)
    Y = X if out is None else out
    check(h.shira_xs_group_norm_to(X.ctypes.data, X.shape[0], X.shape[1], X.strides[0], Y.ctypes.data, Y.strides[0],
                                   cl.ctypes.data, cl.size,
                                None if od is None else od.ctypes.data, st.ctypes.data, st.size - 1,
                                None if ps is None else ps.ctypes.data, 0 if ps is None else ps.size - 1,
                                None if up is None else up.ctypes.data, _PRE[pre], float(log_eps),
                                0 if clip is None else 1, float(q[0]), float(q[1]), int(clip_min_n), 1 if z else 0,
                                int(min_n), int(threads)), "shira_xs_group_norm_to")
    return Y


_FC_DONE: list[bool] = []


_LAY_DONE: list = []


def layout(date_code: np.ndarray, group_code: np.ndarray | None = None, n_dates: int | None = None,
           n_groups: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    dc = np.ascontiguousarray(date_code, dtype=np.int32)
    gc = None if group_code is None else np.ascontiguousarray(group_code, dtype=np.int32)
    n = int(dc.size)
    assert dc.ndim == 1 and n >= 1 and (gc is None or gc.shape == dc.shape)
    nd = int(dc.max()) + 1 if n_dates is None else int(n_dates)
    ng = 1 if gc is None else (int(gc.max()) + 1 if n_groups is None else int(n_groups))
    h = lib()
    if not _LAY_DONE:
        h.shira_xs_layout.argtypes = [_P, _P, _I64, _I32, _I32, _P, _P, _P, _P, _P]
        h.shira_xs_layout.restype = ctypes.c_int
        _LAY_DONE.append(True)
    order = np.empty(n, dtype=np.int64)
    starts = np.empty(n + 1, dtype=np.int64)
    pstarts = np.empty(min(nd, n) + 1, dtype=np.int64)
    ns, npar = ctypes.c_int64(0), ctypes.c_int64(0)
    rc = h.shira_xs_layout(dc.ctypes.data, None if gc is None else gc.ctypes.data, n, nd, ng, order.ctypes.data,
                           starts.ctypes.data, ctypes.byref(ns), pstarts.ctypes.data, ctypes.byref(npar))
    if rc == 2:
        return None
    check(rc, "shira_xs_layout")
    return order, starts[:ns.value + 1].copy(), pstarts[:npar.value + 1].copy()


def finite_counts(X: np.ndarray, date_idx: np.ndarray, n_dates: int, cols=None, threads: int | None = None) -> np.ndarray:
    assert isinstance(X, np.ndarray) and X.ndim == 2 and X.dtype == np.float32 and X.flags.c_contiguous
    di = np.ascontiguousarray(date_idx, dtype=np.int32)
    assert di.shape == (X.shape[0],) and n_dates >= 1
    cl = np.arange(X.shape[1], dtype=np.int32) if cols is None else np.ascontiguousarray(cols, dtype=np.int32)
    if threads is None:
        from . import _threads
        budget = _threads.env_budget()
        threads = min(budget, _threads.performance_cores() or budget)
    h = lib()
    if not _FC_DONE:
        h.shira_finite_counts.argtypes = [_P, _I64, _I64, _I64, _P, _I32, _P, _I32, _P, _I32]
        h.shira_finite_counts.restype = ctypes.c_int
        _FC_DONE.append(True)
    out = np.empty((int(n_dates), cl.size), dtype=np.int64)
    check(h.shira_finite_counts(X.ctypes.data, X.shape[0], X.shape[1], X.strides[0], cl.ctypes.data, cl.size,
                                di.ctypes.data, int(n_dates), out.ctypes.data, int(threads)), "shira_finite_counts")
    return out


_TK_DONE: list[bool] = []


def take(X: np.ndarray, rows=None, cols=None, out: np.ndarray | None = None, threads: int | None = None) -> np.ndarray:
    assert isinstance(X, np.ndarray) and X.ndim == 2 and X.dtype == np.float32 and X.flags.c_contiguous
    ri = None
    if rows is not None:
        r = np.asarray(rows)
        ri = np.ascontiguousarray(np.flatnonzero(r) if r.dtype == np.bool_ else r, dtype=np.int64)
        assert ri.ndim == 1 and ri.size >= 1 and (r.dtype != np.bool_ or r.shape == (X.shape[0],))
    ci = None if cols is None else np.ascontiguousarray(cols, dtype=np.int32)
    nr, nc = (X.shape[0] if ri is None else ri.size), (X.shape[1] if ci is None else ci.size)
    if out is None:
        out = np.empty((nr, nc), dtype=np.float32)
    assert out.shape == (nr, nc) and out.dtype == np.float32 and out.flags.c_contiguous and out.flags.writeable
    if threads is None:
        from . import _threads
        budget = _threads.env_budget()
        threads = min(budget, _threads.performance_cores() or budget)
    h = lib()
    if not _TK_DONE:
        h.shira_take_f32.argtypes = [_P, _I64, _I64, _I64, _P, _I64, _P, _I32, _P, _I64, _I32]
        h.shira_take_f32.restype = ctypes.c_int
        _TK_DONE.append(True)
    check(h.shira_take_f32(X.ctypes.data, X.shape[0], X.shape[1], X.strides[0], None if ri is None else ri.ctypes.data, nr,
                           None if ci is None else ci.ctypes.data, nc, out.ctypes.data, out.strides[0], int(threads)),
          "shira_take_f32")
    return out
