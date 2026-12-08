from __future__ import annotations

import ctypes
from collections.abc import Callable

import numpy as np

from ._lib import check, lib

_P = ctypes.c_void_p
_I32, _I64, _D, _INT = ctypes.c_int32, ctypes.c_int64, ctypes.c_double, ctypes.c_int
_SIGS = {
    "shira_panel_grid": ([_P, _P, _I64, _I32, _I32, _P, _P, _P], _INT),
    "shira_panel_place_block": ([_I64, _P, _I32, _I32, _I32, _P, _P, _P, _P, _P, _I64, _I32, _P, _P], _INT),
    "shira_panel_raw_out": ([_P, _I64, _I32, _I64, _P, _I64, _I64, _I32], _INT),
    "shira_panel_rank_target": ([_P, _I64, _P, _I32, _I32, _P], _INT),
    "shira_panel_date_moments": ([_P, _I64, _I64, _I64, _P, _I32, _D, _I32, _P, _P, _P], _INT),
    "shira_prep_range_affine_ex": ([_P, _I32, _I64, _I64, _I64, _P, _I32, _P, _P, _I32, _D, _D, _P, _I32, _I32, _I32,
                                    _P, _I64], _INT),
    "shira_xgb_cuts_cols": ([_P, _I64, _I32, _I32, _I32, _I32, _I32, _P, _P, _P], _INT),
    "shira_xgb_bin_cols_c8": ([_P, _I64, _I32, _I32, _I32, _P, _P, _I32, _P, _I64, _I64], _INT),
    "shira_pq_ctx_new": ([_P, _P, _I32, _P, _I32, _P], _P),
    "shira_pq_ctx_free": ([_P], None),
    "shira_panel_read_block": ([_P, _I64, _I32, _P, _P, _I64, _I32, _P, _P, _P, _P, ctypes.c_char_p, _I32], _INT),
    "shira_panel_read_block_counts": ([_P, _I64, _I32, _P, _P, _I64, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P,
                                       ctypes.c_char_p, _I32], _INT),
    "shira_panel_rowsf32_from_cols": ([_P, _I64, _I32, _P, _I64, _I64, _P, _I32, _I32], _INT),
    "shira_pq_file_fp": ([ctypes.c_char_p, _P, ctypes.c_char_p, _I32], _INT),
    "shira_panel_cols4_from_rows": ([_P, _I64, _I32, _I64, _P, _I32], _INT),
    "shira_panel_rows4_from_cols": ([_P, _I64, _I32, _P, _I32], _INT),
    "shira_panel_rows8_from_cols": ([_P, _I64, _I32, _P, _I32], _INT),
    "shira_xgb_cuts_colptrs": ([_P, _I64, _I32, _I32, _I32, _P, _P, _P], _INT),
    "shira_xgb_bin_colptrs_c8": ([_P, _I64, _I32, _P, _P, _I32, _P], _INT),
    "shira_panel_name_ids": ([ctypes.c_char_p, _I64, _I64, _P, _P, _I64], _I64),
    "shira_panel_remap": ([_P, _I64, _P, _I64], _INT),
    "shira_panel_codes4": ([_P, _I64, _I32, _I64, _P, _I32, _P, _P, _D, _D, _I32, _P, _I64, _I64, _I32], _INT),
    "shira_panel_series_shift": ([_I32, _P, _P, _I32, _I32, _P], _INT),
    "shira_panel_place_series": ([_I32, _P, _P, _P, _P, _I32, _P, _I32, _I32, _P, _I64, _P, _P], _INT),
    "shira_panel_feature_block": ([_P, _I64, _I32, _P, _P, _P, _P, _P, _I64, _I32, _P, _P, _P, _P, ctypes.c_char_p,
                                   _I32], _INT),
    "shira_panel_series_window": ([_I32, _P, _P, _I32, _I32, _I32, _I32, _P], _INT),
    "shira_panel_feature_block2": ([_P, _I64, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _I64, _I32, _P, _P, _P, _P,
                                    ctypes.c_char_p, _I32], _INT),
}
OPS = {"mean": 0, "sum": 1, "std": 2, "min": 3, "max": 4, "count": 5}
WIN_MAX = 5000
LAG_MAX, AGE_MAX = 1000, 400
_DONE: list[bool] = []
CLIP, MIN_SD, MAX_BIN = 4.0, 1e-12, 256
Feed = Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray]]


def _l() -> ctypes.CDLL:
    h = lib()
    if not _DONE:
        for name, (args, res) in _SIGS.items():
            fn = getattr(h, name)
            fn.argtypes, fn.restype = args, res
        _DONE.append(True)
    return h


def _window(spec: dict, key: str) -> tuple[int, int, int]:
    if "op" not in spec:
        if "window" in spec or "min_samples" in spec:
            raise ValueError(f"{key}: window / min_samples need an op")
        return -1, 0, 0
    op, w = spec["op"], spec.get("window")
    if op not in OPS:
        raise ValueError(f"{key}: op must be one of {sorted(OPS)}, got {op!r}")
    if w != "expanding" and not (type(w) is int and 2 <= w <= WIN_MAX):
        raise ValueError(f"{key}: window must be 'expanding' or a whole number of stored rows in 2..{WIN_MAX}, got {w!r}")
    wn = 0 if w == "expanding" else w
    ms = spec.get("min_samples", 2 if wn == 0 else max(2, wn // 4))
    if not (type(ms) is int and 1 <= ms <= (wn or WIN_MAX)):
        raise ValueError(f"{key}: min_samples must be a whole number in 1..window, got {ms!r}")
    return OPS[op], wn, ms


def _xs(spec: dict, key: str) -> tuple[str, float, float, bool]:
    x, z = spec.get("xs"), spec.get("z", False)
    if x is None:
        if "z" in spec:
            raise ValueError(f"{key}: z needs an xs transform")
        return "", 0.0, 0.0, False
    if not isinstance(z, bool):
        raise ValueError(f"{key}: z must be true or false, got {z!r}")
    if x in ("rank", "gauss"):
        return x, 0.0, 0.0, z
    if isinstance(x, dict) and set(x) == {"winsor"} and len(x["winsor"]) == 2:
        lo, hi = (float(q) for q in x["winsor"])
        if not 0.0 <= lo < hi <= 1.0:
            raise ValueError(f"{key}: winsor needs 0 <= lo < hi <= 1, got {x['winsor']!r}")
        return "winsor", lo, hi, True
    raise ValueError(f"{key}: xs must be 'rank', 'gauss' or {{'winsor': [lo, hi]}}, got {x!r}")


def feature(spec) -> dict:
    if isinstance(spec, str):
        assert spec and "|" not in spec, f"bad key name {spec!r}"
        return {"key": spec, "op": -1, "window": 0, "ms": 0, "lag": 0, "asof": 0, "xs": "", "lo": 0.0, "hi": 0.0,
                "z": False, "id": spec}
    allowed = {"key", "lag", "asof_max_age", "op", "window", "min_samples", "xs", "z"}
    assert isinstance(spec, dict) and set(spec) <= allowed, f"unknown spec fields in {spec!r}"
    key = spec.get("key")
    assert isinstance(key, str) and key and "|" not in key, f"bad key name in {spec!r}"
    lag, age = spec.get("lag", 0), spec.get("asof_max_age", 0)
    if "lag" in spec and not (type(lag) is int and 1 <= lag <= LAG_MAX):
        raise ValueError(f"{key}: lag must be a whole number of stored rows in 1..{LAG_MAX}, got {lag!r}")
    if "asof_max_age" in spec and not (type(age) is int and 1 <= age <= AGE_MAX):
        raise ValueError(f"{key}: asof_max_age must be a whole number of days in 1..{AGE_MAX}, got {age!r}")
    op, wn, ms = _window(spec, key)
    win = f"|op={spec['op']}|w={'exp' if wn == 0 else wn}|ms={ms}" if op >= 0 else ""
    xs, lo, hi, z = _xs(spec, key)
    xid = (f"|xs=winsor:{lo!r}:{hi!r}" if xs == "winsor" else f"|xs={xs}" + ("|z=1" if z else "")) if xs else ""
    fid = key + win + (f"|lag={lag}" if lag else "") + (f"|asof={age}" if age else "") + xid
    return {"key": key, "op": op, "window": wn, "ms": ms, "lag": int(lag), "asof": int(age), "xs": xs, "lo": lo,
            "hi": hi, "z": z, "id": fid}


def feature_files(signals: str, f: dict, years: set[int], day0: int) -> list[str]:
    import os
    p = os.path.join(signals, f"{f['key']}.parquet")
    if not os.path.isdir(p):
        return [p]
    y1 = max(years)
    ya = int(str(np.datetime64(int(day0) - f["asof"], "D"))[:4])
    if f["lag"] > 0 or f.get("op", -1) >= 0:
        def want(y: int) -> bool: return y <= y1
    elif f["asof"] > 0:
        def want(y: int) -> bool: return y in years or ya <= y <= y1
    else:
        def want(y: int) -> bool: return y in years
    return [os.path.join(p, x) for x in sorted(os.listdir(p))
            if x.endswith(".parquet") and (not x[:-8].isdigit() or want(int(x[:-8])))]


class Panel:

    def __init__(self, days: np.ndarray, names: np.ndarray, threads: int | None = None,
                 name_list: np.ndarray | None = None):
        if threads is None:
            from . import _threads
            budget = _threads.env_budget()
            threads = min(budget, _threads.performance_cores() or budget)
        days = np.asarray(days)
        assert days.ndim == 1 and days.shape == np.shape(names) and days.size > 0, "one day and one name per row"
        self.days, did = np.unique(days, return_inverse=True)
        if name_list is None:
            self.names, nid = _name_ids(np.asarray(names))
        else:
            self.names, nid = np.asarray(name_list), np.ascontiguousarray(names, dtype=np.int32)
            assert nid.size == days.size and (nid.size == 0 or (int(nid.min()) >= 0 and int(nid.max()) < self.names.size))
        self.n, self.nd, self.nn, self.threads = int(days.size), int(self.days.size), int(self.names.size), int(threads)
        self.rowmap = np.empty(self.nd * self.nn, dtype=np.int32)
        self.starts = np.empty(self.nd + 1, dtype=np.int64)
        self.order = np.empty(self.n, dtype=np.int64)
        d32, n32 = np.ascontiguousarray(did, dtype=np.int32), np.ascontiguousarray(nid, dtype=np.int32)
        check(_l().shira_panel_grid(d32.ctypes.data, n32.ctypes.data, self.n, self.nd, self.nn, self.rowmap.ctypes.data,
                                    self.starts.ctypes.data, self.order.ctypes.data), "shira_panel_grid")
        assert int(self.starts[-1]) == self.n
        self.row_name = np.empty(self.n, dtype=np.int32)
        self.row_name[self.order] = n32
        self.row_day = np.repeat(self.days.astype(np.int32), np.diff(self.starts))

    def ids(self, days: np.ndarray, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _lookup(self.names, names), _lookup(self.days, days)

    def rank_target(self, y_in_order: np.ndarray) -> np.ndarray:
        y = np.ascontiguousarray(y_in_order, dtype=np.float64)
        assert y.size == self.n
        out = np.empty(self.n, dtype=np.float64)
        check(_l().shira_panel_rank_target(y.ctypes.data, self.n, self.starts.ctypes.data, self.nd, self.threads,
                                           out.ctypes.data), "shira_panel_rank_target")
        return out


class StoreReader:

    def __init__(self, panel: Panel, store: str):
        import os
        enc = [str(s).encode() for s in panel.names]
        self.off = np.zeros(len(enc) + 1, dtype=np.int64)
        self.off[1:] = np.cumsum([len(b) for b in enc])
        self.blob = ctypes.create_string_buffer(b"".join(enc), max(1, int(self.off[-1])))
        self.days = np.ascontiguousarray(panel.days, dtype=np.int32)
        self.panel, self.dir = panel, os.path.join(store, "signals")
        self.ctx = _l().shira_pq_ctx_new(self.blob, self.off.ctypes.data, panel.nn, self.days.ctypes.data, panel.nd,
                                         panel.rowmap.ctypes.data)
        assert self.ctx, "shira_pq_ctx_new refused the panel"
        y0 = int(str(np.datetime64(int(self.days[0]), "D"))[:4])
        y1 = int(str(np.datetime64(int(self.days[-1]), "D"))[:4])
        self.years = set(range(y0, y1 + 1))
        self.secs = np.zeros(8)
        self.files_opened = 0
        self.series_secs = np.zeros(3)
        self._last: dict = {}
        self.fps: dict = {}

    def files(self, key) -> bytes:
        f = key if isinstance(key, dict) and "id" in key else feature(key)
        return "\n".join(feature_files(self.dir, f, self.years, int(self.days[0]))).encode()

    def read(self, keys: list, blk: np.ndarray, placed: np.ndarray, dups: np.ndarray) -> None:
        fs = [feature(k) for k in keys]
        series = [j for j, f in enumerate(fs) if f["lag"] or f["asof"] or f["op"] >= 0]
        lists = [b"" if j in series else self.files(f) for j, f in enumerate(fs)]
        self._last = {}
        if len(series) < len(fs):
            self._call_plain(lists, blk, placed, dups)
        if series:
            self._call_series(fs, series, blk, placed, dups)
        for j, f in enumerate(fs):
            self.fps[f["id"]] = self._last.get(j, [])

    def _fp_rows(self, files: list[str], fps: np.ndarray, i: int) -> list:
        import os
        return [[os.path.relpath(f, self.dir), int(fps[3 * (i + q)]), int(fps[3 * (i + q) + 1]),
                 format(int(fps[3 * (i + q) + 2]) & 0xFFFFFFFFFFFFFFFF, "016x")] for q, f in enumerate(files)]

    def _call_plain(self, lists: list[bytes], blk: np.ndarray, placed: np.ndarray, dups: np.ndarray) -> None:
        nk = len(lists)
        per = [_listed(x) for x in lists]
        nf = sum(len(p) for p in per)
        self.files_opened += nf
        paths = (ctypes.c_char_p * nk)(*lists)
        secs, err, fps = np.zeros(8), ctypes.create_string_buffer(1024), np.zeros(3 * max(nf, 1), dtype=np.int64)
        rc = _l().shira_panel_read_block(self.ctx, self.panel.n, nk, paths, blk.ctypes.data, blk.shape[1],
                                         self.panel.threads, placed.ctypes.data, dups.ctypes.data, secs.ctypes.data,
                                         fps.ctypes.data, err, 1024)
        assert rc == 0, f"shira_panel_read_block rc={rc}: {err.value.decode(errors='replace')}"
        self.secs[:3] += secs[:3]
        self.secs[3] = secs[3]
        self.secs[4:7] += secs[4:7]
        i = 0
        for j, files in enumerate(per):
            if files:
                self._last[j] = self._fp_rows(files, fps, i)
            i += len(files)

    def read_counts(self, keys: list, blk: np.ndarray, placed: np.ndarray, dups: np.ndarray, starts: np.ndarray) -> dict:
        fs = [feature(k) for k in keys]
        assert all(f["op"] < 0 and not f["lag"] and not f["asof"] and not f["xs"] for f in fs), "plain keys only"
        nk, nd = len(keys), int(self.days.size)
        lists = [self.files(f) for f in fs]
        per = [_listed(x) for x in lists]
        nf = sum(len(q) for q in per)
        self.files_opened += nf
        paths = (ctypes.c_char_p * nk)(*lists)
        out = {"matched": np.zeros((nk, nd), dtype=np.int32), "on_row": np.zeros((nk, nd), dtype=np.int32),
               "repeats": np.zeros((nk, nd), dtype=np.int32), "loose": np.zeros(nk, dtype=np.int64),
               "timestamp": np.zeros(nk, dtype=np.int32)}
        st = np.ascontiguousarray(starts, dtype=np.int64)
        assert st.shape == (nd + 1,) and int(st[-1]) == blk.shape[0]
        secs, err, fps = np.zeros(8), ctypes.create_string_buffer(1024), np.zeros(3 * max(nf, 1), dtype=np.int64)
        rc = _l().shira_panel_read_block_counts(self.ctx, blk.shape[0], nk, paths, blk.ctypes.data, blk.shape[1],
                                                self.panel.threads, placed.ctypes.data, dups.ctypes.data, secs.ctypes.data,
                                                fps.ctypes.data, st.ctypes.data, out["matched"].ctypes.data,
                                                out["on_row"].ctypes.data, out["repeats"].ctypes.data,
                                                out["loose"].ctypes.data, out["timestamp"].ctypes.data, err, 1024)
        assert rc == 0, f"shira_panel_read_block_counts rc={rc}: {err.value.decode(errors='replace')}"
        self.secs[:3] += secs[:3]
        i = 0
        for j, (f, files) in enumerate(zip(fs, per)):
            self.fps[f["id"]] = self._fp_rows(files, fps, i) if files else []
            i += len(files)
        return out

    def _call_series(self, fs: list[dict], series: list[int], blk, placed: np.ndarray, dups: np.ndarray) -> None:
        lists = [self.files(fs[j]) for j in series]
        per = [_listed(x) for x in lists]
        nf, ns = sum(len(p) for p in per), len(series)
        self.files_opened += nf
        paths = (ctypes.c_char_p * ns)(*lists)
        cols = np.array(series, dtype=np.int32)
        lags = np.array([fs[j]["lag"] for j in series], dtype=np.int32)
        ages = np.array([fs[j]["asof"] for j in series], dtype=np.int32)
        ops, wins, mss = (np.array([fs[j][f] for j in series], dtype=np.int32) for f in ("op", "window", "ms"))
        pl, dp = np.zeros(ns, dtype=np.int64), np.zeros(ns, dtype=np.int64)
        secs, err, fps = np.zeros(6), ctypes.create_string_buffer(1024), np.zeros(3 * max(nf, 1), dtype=np.int64)
        rc = _l().shira_panel_feature_block2(self.ctx, self.panel.n, ns, paths, cols.ctypes.data, ops.ctypes.data,
                                             wins.ctypes.data, mss.ctypes.data, lags.ctypes.data, ages.ctypes.data,
                                             blk.ctypes.data, blk.shape[1], self.panel.threads, pl.ctypes.data,
                                             dp.ctypes.data, secs.ctypes.data, fps.ctypes.data, err, 1024)
        assert rc == 0, f"shira_panel_feature_block2 rc={rc}: {err.value.decode(errors='replace')}"
        self.secs[:3] += secs[:3]
        self.series_secs += secs[3:6]
        i = 0
        for q, j in enumerate(series):
            placed[j], dups[j] = pl[q], dp[q]
            self._last[j] = self._fp_rows(per[q], fps, i)
            i += len(per[q])

    def close(self) -> None:
        if self.ctx:
            _l().shira_pq_ctx_free(self.ctx)
            self.ctx = None


def rows_f32_from_cols(cols: list, n: int, out: np.ndarray, c0: int = 0, order: np.ndarray | None = None,
                       threads: int = 1) -> None:
    K = len(cols)
    assert K >= 1 and n >= 1 and out.dtype == np.float32 and out.ndim == 2 and 0 <= c0 and c0 + K <= out.shape[1]
    assert all(c.dtype == np.float32 and c.shape == (n,) for c in cols), "columns: float32, n values"
    f_order = bool(out.flags.f_contiguous) and not bool(out.flags.c_contiguous)
    assert f_order or out.flags.c_contiguous, "out: C or F contiguous"
    ld = out.shape[0] if f_order else out.shape[1]
    od = None
    if order is not None:
        od = np.ascontiguousarray(order, dtype=np.int64)
        assert od.shape == (n,) and int(od.min()) >= 0 and int(od.max()) < out.shape[0], "order: n rows of out"
    else:
        assert n <= out.shape[0]
    ptrs = (ctypes.c_void_p * K)(*[c.ctypes.data for c in cols])
    check(_l().shira_panel_rowsf32_from_cols(ptrs, n, K, out.ctypes.data, ld, c0, None if od is None else od.ctypes.data,
                                             1 if f_order else 0, int(threads)), "shira_panel_rowsf32_from_cols")


def _listed(x: bytes) -> list[str]:
    return [q for q in x.decode().split("\n") if q and not q.startswith("\x01")] if x else []


def _name_ids(names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = names.tolist()
    blob = ("\n".join(vals) if names.dtype.kind in "OU" else b"\n".join(vals).decode()).encode()
    assert blob.count(b"\n") == len(vals) - 1, "a name holds a newline"
    m = len(vals)
    ids, first = np.empty(m, dtype=np.int32), np.empty(m, dtype=np.int64)
    k = _l().shira_panel_name_ids(blob, len(blob), m, ids.ctypes.data, first.ctypes.data, m)
    assert k > 0, f"shira_panel_name_ids rc={k}"
    uniq = names[first[:k]]
    order = np.argsort(uniq, kind="stable")
    rank = np.empty(k, dtype=np.int32)
    rank[order] = np.arange(k, dtype=np.int32)
    check(_l().shira_panel_remap(ids.ctypes.data, m, rank.ctypes.data, k), "shira_panel_remap")
    return uniq[order], ids


def _lookup(sorted_vals: np.ndarray, vals) -> np.ndarray:
    v = np.asarray(vals)
    pos = np.searchsorted(sorted_vals, v)
    pos = np.minimum(pos, sorted_vals.size - 1)
    hit = sorted_vals[pos] == v
    return np.where(hit, pos, -1).astype(np.int32)


def exact_mode() -> bool:
    import os
    return os.environ.get("SHIRA_XGB_MODE", "").strip().lower() == "ordinary"


def build(panel: Panel, n_keys: int, feed, raw: bool | None = None, z: bool | None = None, codes: bool = True,
          block: int = 8, on_block: Callable | None = None, progress: Callable | None = None, bits: int | None = None,
          into: dict | None = None) -> dict:
    exact = exact_mode()
    bits = (8 if exact else 4) if bits is None else bits
    raw = exact if raw is None else raw
    z = exact if z is None else z
    assert n_keys >= 1 and 1 <= block <= 256 and (raw or z or codes) and bits in (4, 8)
    assert bits == 8 or block % 2 == 0, "bits 4 packs two columns a byte: an even block"
    n, K = panel.n, int(n_keys)
    out: dict = {"placed": np.zeros(K, dtype=np.int64), "dups": np.zeros(K, dtype=np.int64), "K": K, "bits": bits,
                 "secs": {"read": 0.0, "raw": 0.0, "moments": 0.0, "transform": 0.0, "codes": 0.0}}
    into = into or {}
    for name, want, dt in (("raw", raw, np.float32), ("z", z, np.float32), ("codes", codes, np.uint8)):
        shape = (n, (K + 1) // 2) if name == "codes" and bits == 4 else (n, K)
        arr = into.get(name) if want else None
        assert arr is None or (arr.shape == shape and arr.dtype == dt and arr.flags.c_contiguous), f"into[{name}]"
        out[name] = arr if arr is not None else (np.empty(shape, dtype=dt) if want else None)
    if codes:
        out["coded"] = {"bits": bits, "cols": K, "table": 1 if bits == 4 else 0, "missing": 8 if bits == 4 else -1}
    cuts = {"ptrs": [], "values": [], "min": []}
    blk = np.empty((n, block), dtype=np.float64)
    ztmp = None if z or not codes or bits == 4 else np.empty((n, block), dtype=np.float32)
    for c0 in range(0, K, block):
        c1 = min(K, c0 + block)
        _block(panel, feed, c0, c1, blk, out, ztmp, cuts, on_block)
        if progress is not None:
            progress(c1, K)
    if codes and bits == 8:
        out["cuts"] = _join_cuts(cuts)
    return out


def _fill_block(panel: Panel, feed, c0: int, c1: int, blk: np.ndarray, out: dict) -> None:
    nk, placed, dups = c1 - c0, out["placed"][c0:c1], out["dups"][c0:c1]
    if isinstance(feed, tuple):
        reader, keys = feed
        reader.read(list(keys[c0:c1]), blk, placed, dups)
        return
    arrs = [(np.ascontiguousarray(a, dtype=np.int32), np.ascontiguousarray(d, dtype=np.int32),
             np.ascontiguousarray(v, dtype=np.float64)) for a, d, v in (feed(k) for k in range(c0, c1))]
    pa, pd, pv = ((_P * nk)(*[t[i].ctypes.data for t in arrs]) for i in range(3))
    cnt = np.array([t[2].size for t in arrs], dtype=np.int64)
    check(_l().shira_panel_place_block(panel.n, panel.rowmap.ctypes.data, panel.nd, panel.nn, nk, pa, pd, pv,
                                       cnt.ctypes.data, blk.ctypes.data, blk.shape[1], panel.threads,
                                       placed.ctypes.data, dups.ctypes.data), "shira_panel_place_block")


def _apply_xs(panel: Panel, feed, c0: int, c1: int, blk: np.ndarray) -> dict:
    if not isinstance(feed, tuple):
        return {}
    from . import panel_xs
    done = {}
    for j, spec in enumerate(feed[1][c0:c1]):
        f = feature(spec)
        if not f["xs"]:
            continue
        col = np.ascontiguousarray(blk[:, j:j + 1])
        g = panel_xs.xs(col, panel.starts, "gauss", threads=panel.threads, dtype=np.float64) if f["xs"] == "rank" else None
        blk[:, j] = panel_xs.xs(col, panel.starts, f["xs"], *((f["lo"], f["hi"]) if f["xs"] == "winsor" else (0.01, 0.99)), panel.threads,
                                np.float64)[:, 0]
        if not f["z"]:
            done[j] = (f, g)
    return done


def _block(panel: Panel, feed, c0: int, c1: int, blk: np.ndarray, out: dict, ztmp, cuts: dict, on_block) -> None:
    import time
    h, nk, n, th, sec = _l(), c1 - c0, panel.n, panel.threads, out["secs"]
    t = time.perf_counter()
    _fill_block(panel, feed, c0, c1, blk, out)
    xs_cols = _apply_xs(panel, feed, c0, c1, blk)
    bs, (raw, K) = blk.shape[1], (out["raw"], int(out["K"]))
    t, sec["read"] = time.perf_counter(), sec["read"] + time.perf_counter() - t
    check(h.shira_panel_raw_out(blk.ctypes.data, n, nk, bs, raw.ctypes.data if raw is not None else None, K, c0, th),
          "shira_panel_raw_out")
    t, sec["raw"] = time.perf_counter(), sec["raw"] + time.perf_counter() - t
    if out["z"] is None and out["codes"] is None:
        return
    nd = panel.nd
    shift, scale = np.empty((nd, nk)), np.empty((nd, nk))
    check(h.shira_panel_date_moments(blk.ctypes.data, n, nk, bs * 8, panel.starts.ctypes.data, nd, MIN_SD, th,
                                     shift.ctypes.data, scale.ctypes.data, None), "shira_panel_date_moments")
    fill = np.zeros((nd, nk))
    for j, (f, _) in xs_cols.items():
        shift[:, j], scale[:, j], fill[:, j] = 0.0, 1.0, 0.5 if f["xs"] == "rank" else 0.0
    if on_block is not None:
        z64 = np.empty((n, nk))
        _affine(h, blk, n, nk, bs, panel, shift, scale, fill, 0, z64, nk, 0, th)
        on_block(c0, c1, z64)
    t, sec["moments"] = time.perf_counter(), sec["moments"] + time.perf_counter() - t
    if out["bits"] == 4 and out["codes"] is not None:
        src = blk
        if any(g is not None for _, g in xs_cols.values()):
            src = blk.copy()
            for j, (_, g) in xs_cols.items():
                if g is not None:
                    src[:, j] = g[:, 0]
        check(h.shira_panel_codes4(src.ctypes.data, n, nk, bs, panel.starts.ctypes.data, nd, shift.ctypes.data,
                                   scale.ctypes.data, -CLIP, CLIP, th, out["codes"].ctypes.data, (K + 1) // 2, c0, 1),
              "shira_panel_codes4")
        t, sec["codes"] = time.perf_counter(), sec["codes"] + time.perf_counter() - t
    if out["z"] is None and (out["codes"] is None or out["bits"] == 4):
        return
    zdst, zcols, zc0 = (out["z"], K, c0) if out["z"] is not None else (ztmp, ztmp.shape[1], 0)
    _affine(h, blk, n, nk, bs, panel, shift, scale, fill, 1, zdst, zcols, zc0, th)
    t, sec["transform"] = time.perf_counter(), sec["transform"] + time.perf_counter() - t
    if out["codes"] is not None and out["bits"] == 8:
        _codes(h, zdst, n, zcols, zc0, zc0 + nk, out["codes"], K, c0, th, cuts)
    sec["codes"] += time.perf_counter() - t


def _affine(h, blk, n, nk, bs, panel, shift, scale, fill, out_kind, dst, dst_cols, d0, th) -> None:
    item = 4 if out_kind == 1 else 8
    base = dst.ctypes.data + d0 * item
    check(h.shira_prep_range_affine_ex(blk.ctypes.data, 0, n, nk, bs * 8, panel.starts.ctypes.data, panel.nd,
                                       shift.ctypes.data, scale.ctypes.data, 1, -CLIP, CLIP, fill.ctypes.data, 1,
                                       out_kind, th, base, dst_cols * item), "shira_prep_range_affine_ex")


def _codes(h, zsrc, n, zcols, a, b, codes, K, c0, th, cuts: dict) -> None:
    m = b - a
    ptrs, vals, mins = np.zeros(m + 1, dtype=np.uint32), np.zeros(m * MAX_BIN, dtype=np.float32), np.zeros(m, np.float32)
    check(h.shira_xgb_cuts_cols(zsrc.ctypes.data, n, zcols, a, b, MAX_BIN, th, ptrs.ctypes.data, vals.ctypes.data,
                                mins.ctypes.data), "shira_xgb_cuts_cols")
    check(h.shira_xgb_bin_cols_c8(zsrc.ctypes.data, n, zcols, a, b, ptrs.ctypes.data, vals.ctypes.data, th,
                                  codes.ctypes.data, K, c0), "shira_xgb_bin_cols_c8 (a NaN in z is refused)")
    cuts["ptrs"].append(ptrs)
    cuts["values"].append(vals[: int(ptrs[-1])])
    cuts["min"].append(mins)


def _join_cuts(cuts: dict) -> dict:
    off, ptrs = 0, [np.zeros(1, dtype=np.uint32)]
    for p in cuts["ptrs"]:
        ptrs.append(p[1:] + off)
        off += int(p[-1])
    return {"ptrs": np.concatenate(ptrs), "values": np.concatenate(cuts["values"]), "min": np.concatenate(cuts["min"])}


def load(store: str, days, names, keys: list[str], target_key: str, cache: str | None = None, bits: int | None = None,
         threads: int | None = None, block: int = 8) -> dict:
    import time
    t0 = time.perf_counter()
    P = Panel(np.asarray(days, dtype=np.int32), np.asarray(names), threads)
    bits = (8 if exact_mode() else 4) if bits is None else bits
    if cache is not None:
        from . import panel_cache
        return panel_cache.load(cache, store, P, list(keys), target_key, bits, block)
    ids = [feature(k)["id"] for k in keys]
    assert len(set(ids)) == len(ids), "a feature is asked twice"
    R = StoreReader(P, store)
    o = build(P, len(keys), (R, list(keys)), raw=False, z=False, codes=True, bits=bits, block=block)
    blk = np.empty((P.n, 1))
    placed, dups = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    R.read([target_key], blk, placed, dups)
    check(_l().shira_panel_raw_out(blk.ctypes.data, P.n, 1, 1, None, 1, 0, P.threads), "shira_panel_raw_out")
    y = P.rank_target(blk[:, 0])
    opened = R.files_opened
    R.close()
    out = {"codes": o["codes"], "coded": o["coded"], "y_fit": y, "days": P.row_day, "name_id": P.row_name,
           "names": P.names, "report": {"state": "built", "files_opened": opened,
                                        "seconds": round(time.perf_counter() - t0, 3)}}
    if bits == 4:
        out["nbf"] = np.full(len(keys), 16, dtype=np.int32)
    else:
        out["nbf"] = np.diff(o["cuts"]["ptrs"]).astype(np.int32)
        out["cuts"] = o["cuts"]
    return out
