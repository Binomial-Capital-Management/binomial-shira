from __future__ import annotations

import ctypes

import numpy as np

from ._lib import check, lib

_P, _I32, _I64, _D = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_DAY_SHIFT = np.int64(1) << 17
_DONE: list[bool] = []


def _l() -> ctypes.CDLL:
    h = lib()
    if not _DONE:
        h.shira_mte_encode.argtypes = [_P, _I32, _I32, _I32, _D, _D, _D, _P, _P, _P, _P, _I64, _P, _P, _P, _P, _I64, _P, _P,
                                       _P, _P, _P, _P, _I64, _P, _P, _I64, _P, _I64, _P, _P, _I32, _P, _I32]
        h.shira_mte_encode.restype = ctypes.c_int
        _DONE.append(True)
    return h


def _starts(seg: np.ndarray) -> np.ndarray:
    first = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    return np.r_[first, seg.size].astype(np.int64)


class Encoder:

    def __init__(self, n_dates: int, e_tid: np.ndarray, e_didx: np.ndarray, e_days: np.ndarray, e_ret: np.ndarray,
                 g_gid: np.ndarray, g_didx: np.ndarray, g_days: np.ndarray, g_ret: np.ndarray, q_tid: np.ndarray,
                 q_gid: np.ndarray, q_didx: np.ndarray, q_days: np.ndarray, horizon: int, *,
                 half_life_days: float = 730.0, n_buckets: int = 5, k_group: float = 2.0, k_ticker: float = 3.0) -> None:
        assert horizon >= 1 and n_dates >= 1 and 1 <= n_buckets <= 16
        assert e_tid.size > 0 and g_gid.size > 0 and q_tid.size > 0, "empty encoder inputs"
        assert int(max(e_days.max(), g_days.max(), q_days.max())) < int(_DAY_SHIFT) and int(min(e_days.min(), g_days.min(), q_days.min())) >= 0
        self.n_dates, self.nb, self.horizon = int(n_dates), int(n_buckets), float(horizon)
        self.kg, self.kt = float(k_group), float(k_ticker)
        e_days, g_days, q_days = (np.asarray(a, dtype=np.int64) for a in (e_days, g_days, q_days))
        order = np.argsort(e_tid.astype(np.int64) * _DAY_SHIFT + e_days, kind="stable")
        self.e_didx = np.ascontiguousarray(e_didx[order], dtype=np.int32)
        self.e_u = np.ascontiguousarray(2.0 ** (e_days[order].astype(np.float64) / half_life_days))
        self.e_ru = np.ascontiguousarray(np.asarray(e_ret, dtype=np.float64)[order] * self.e_u)
        e_seg = np.asarray(e_tid)[order]
        e_key = e_seg.astype(np.int64) * _DAY_SHIFT + e_days[order]
        self.e_start = _starts(e_seg)
        gorder = np.argsort(g_gid.astype(np.int64) * _DAY_SHIFT + g_days, kind="stable")
        self.g_didx = np.ascontiguousarray(g_didx[gorder], dtype=np.int32)
        self.g_u = np.ascontiguousarray(2.0 ** (g_days[gorder].astype(np.float64) / half_life_days))
        self.g_ru = np.ascontiguousarray(np.asarray(g_ret, dtype=np.float64)[gorder] * self.g_u)
        g_seg = np.asarray(g_gid)[gorder]
        g_key = g_seg.astype(np.int64) * _DAY_SHIFT + g_days[gorder]
        self.g_start = _starts(g_seg)
        self.q_didx = np.ascontiguousarray(q_didx, dtype=np.int32)
        qk_t = np.asarray(q_tid).astype(np.int64) * _DAY_SHIFT + q_days
        qk_g = np.asarray(q_gid).astype(np.int64) * _DAY_SHIFT + q_days
        t_pos = np.searchsorted(e_key, qk_t, side="right") - 1
        t_hit = (t_pos >= 0) & (e_seg[np.clip(t_pos, 0, None)] == np.asarray(q_tid))
        g_pos = np.searchsorted(g_key, qk_g, side="right") - 1
        g_hit = (g_pos >= 0) & (g_seg[np.clip(g_pos, 0, None)] == np.asarray(q_gid))
        self.t_pos = np.ascontiguousarray(np.where(t_hit, t_pos, -1), dtype=np.int64)
        self.g_pos = np.ascontiguousarray(np.where(g_hit, g_pos, -1), dtype=np.int64)
        self.t_ord = np.ascontiguousarray(np.argsort(self.t_pos, kind="stable"), dtype=np.int64)
        self.g_ord = np.ascontiguousarray(np.argsort(self.g_pos, kind="stable"), dtype=np.int64)
        self.q_decay = np.ascontiguousarray(2.0 ** (-q_days.astype(np.float64) / half_life_days))
        self.nq = int(self.q_didx.size)
        assert int(self.q_didx.max()) < n_dates and int(self.e_didx.max()) < n_dates and int(self.g_didx.max()) < n_dates

    def _call(self, pct: np.ndarray, out, feats, perm, cols, lag_perm, lag_cols, threads: int | None) -> None:
        p = np.ascontiguousarray(pct, dtype=np.float64)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        assert p.ndim == 2 and p.shape[1] == self.n_dates, "pct: one percentile per date (NaN = none), per macro"
        if threads is None:
            from . import _threads
            budget = _threads.env_budget()
            threads = min(budget, _threads.performance_cores() or budget)
        m = p.shape[0]
        ptr = lambda a: None if a is None else a.ctypes.data
        n_lag = 0 if lag_perm is None else int(lag_perm.shape[0])
        check(_l().shira_mte_encode(
            p.ctypes.data, m, self.n_dates, self.nb, self.horizon, self.kg, self.kt, self.e_ru.ctypes.data,
            self.e_u.ctypes.data, self.e_didx.ctypes.data, self.e_start.ctypes.data, self.e_start.size - 1,
            self.g_ru.ctypes.data, self.g_u.ctypes.data, self.g_didx.ctypes.data, self.g_start.ctypes.data,
            self.g_start.size - 1, self.q_didx.ctypes.data, self.t_pos.ctypes.data, self.g_pos.ctypes.data,
            self.q_decay.ctypes.data, self.t_ord.ctypes.data, self.g_ord.ctypes.data, self.nq, ptr(out), ptr(feats),
            0 if feats is None else feats.strides[0], ptr(perm), 0 if perm is None else perm.size, ptr(cols),
            ptr(lag_perm), n_lag, ptr(lag_cols), int(threads)), "shira_mte_encode")

    def encode(self, pct: np.ndarray, threads: int | None = None) -> np.ndarray:
        one = np.ndim(pct) == 1
        m = 1 if one else int(np.shape(pct)[0])
        out = np.empty((m, self.nq), dtype=np.float64)
        self._call(pct, out, None, None, None, None, None, threads)
        return out[0] if one else out

    def encode_into(self, feats: np.ndarray, pct: np.ndarray, cols, perm: np.ndarray, *, lag_perm: np.ndarray | None = None,
                    lag_cols=None, threads: int | None = None) -> np.ndarray:
        assert isinstance(feats, np.ndarray) and feats.ndim == 2 and feats.dtype == np.float32 and feats.flags.c_contiguous
        pm = np.ascontiguousarray(perm, dtype=np.int64)
        cl = np.ascontiguousarray(cols, dtype=np.int32)
        assert pm.shape == (feats.shape[0],) and int(pm.max()) < self.nq and int(cl.max()) < feats.shape[1]
        lp = None if lag_perm is None else np.ascontiguousarray(lag_perm, dtype=np.int64)
        lc = None if lag_cols is None else np.ascontiguousarray(lag_cols, dtype=np.int32)
        assert (lp is None) == (lc is None)
        assert lp is None or (lp.ndim == 2 and lp.shape[1] == feats.shape[0] and lc.shape == (lp.shape[0], cl.size))
        self._call(pct, None, feats, pm, cl, lp, lc, threads)
        return feats
