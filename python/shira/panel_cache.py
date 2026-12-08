from __future__ import annotations

import ctypes
import json
import os
import time
from types import SimpleNamespace

import numpy as np

from . import panel as pnl

ALIGN = 64
MAGIC = {"rows": b"SHR1\0\0\0\0", "col": b"SHC1\0\0\0\0", "target": b"SHT1\0\0\0\0", "mat": b"SHM1\0\0\0\0",
         "raw": b"SHX1\0\0\0\0"}


def _create(tmp: str, kind: str, meta: dict, arrays: dict) -> dict:
    meta["arrays"] = {k: {"dtype": np.dtype(dt).str, "shape": list(sh), "offset": 0} for k, (dt, sh) in arrays.items()}
    cap = (len(json.dumps(meta)) + 8192 + 4095) // 4096 * 4096
    off = 16 + cap
    for k, (dt, sh) in arrays.items():
        off = (off + ALIGN - 1) // ALIGN * ALIGN
        meta["arrays"][k]["offset"] = off
        off += int(np.prod(sh)) * np.dtype(dt).itemsize
    meta["json_cap"], meta["kind"] = cap, kind
    with open(tmp, "wb") as f:
        f.truncate(max(off, 16 + cap))
    mm = {k: np.memmap(tmp, dtype=np.dtype(a["dtype"]), mode="r+", offset=a["offset"], shape=tuple(a["shape"]))
          for k, a in meta["arrays"].items() if int(np.prod(a["shape"])) > 0}
    return mm | {"_meta": meta, "_tmp": tmp}


def _finish(path: str, mm: dict) -> None:
    meta, tmp = mm.pop("_meta"), mm.pop("_tmp")
    for a in mm.values():
        a.flush()
    js = json.dumps(meta).encode()
    assert len(js) <= meta["json_cap"], "cache file JSON outgrew its reserved space"
    with open(tmp, "r+b") as f:
        f.write(MAGIC[meta["kind"]] + len(js).to_bytes(8, "little") + js)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _open(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        head = f.read(16)
        meta = json.loads(f.read(int.from_bytes(head[8:], "little")))
    assert head[:8] == MAGIC[meta["kind"]], f"{path}: not a SHIRA panel cache file"
    arr = {k: np.memmap(path, dtype=np.dtype(a["dtype"]), mode="r", offset=a["offset"], shape=tuple(a["shape"]))
           for k, a in meta["arrays"].items() if int(np.prod(a["shape"])) > 0}
    return {"meta": meta, **arr}


def _footer_hash(path: str) -> str:
    out, err = np.zeros(3, dtype=np.int64), ctypes.create_string_buffer(512)
    rc = pnl._l().shira_pq_file_fp(path.encode(), out.ctypes.data, err, 512)
    assert rc == 0, f"shira_pq_file_fp rc={rc}: {err.value.decode(errors='replace')}"
    return format(int(out[2]) & 0xFFFFFFFFFFFFFFFF, "016x")


def _years(days) -> set[int]:
    d = np.unique(np.asarray(days))
    return {int(str(np.datetime64(int(x), "D"))[:4]) for x in d} if d.size else set()


def _stat_fps(signals: str, files: list[str], old: list) -> list:
    prev = {r[0]: r for r in old}
    rows = []
    for p in files:
        st, name = os.stat(p), os.path.relpath(p, signals)
        r = prev.get(name)
        same = r is not None and r[1] == st.st_size and r[2] == st.st_mtime_ns
        rows.append([name, st.st_size, st.st_mtime_ns, r[3] if same else _footer_hash(p)])
    return rows


def _year_of(name: str) -> int | None:
    stem = os.path.basename(name)[:-8]
    return int(stem) if stem.isdigit() else None


def _first_row_of_year(P: pnl.Panel, year: int) -> int:
    d0 = int((np.datetime64(f"{year}-01-01", "D") - np.datetime64("1970-01-01", "D")).astype(int))
    return int(np.searchsorted(P.row_day, d0, side="left"))


def _start_row(P: pnl.Panel, signals: str, f: dict, col: dict | None, memo: dict | None = None) -> int:
    if col is None:
        return 0
    m = col["meta"]
    n_c = int(m["n"])
    memo = {} if memo is None else memo
    if n_c not in memo:
        memo[n_c] = _years(P.row_day[:n_c])
    files = pnl.feature_files(signals, f, memo[n_c], int(P.row_day[0]))
    now = _stat_fps(signals, files, m["fingerprints"])
    old = {r[0]: r for r in m["fingerprints"]}
    names_now = {r[0] for r in now}
    moved = [r[0] for r in now if old.get(r[0]) != r] + [x for x in old if x not in names_now]
    r0 = n_c
    for name in moved:
        y = _year_of(name)
        r0 = 0 if y is None else min(r0, _first_row_of_year(P, y))
    return r0


def _check_rows(P: pnl.Panel, rows: dict | None) -> int:
    if rows is None:
        return 0
    n0 = int(rows["meta"]["n"])
    old_names = rows["meta"]["names"]
    same_names = old_names == [str(x) for x in P.names]
    if P.n < n0 or not np.array_equal(P.row_day[:n0], rows["days"]) or not (
            np.array_equal(P.row_name[:n0], rows["name_id"]) if same_names else
            np.array_equal(P.names[P.row_name[:n0]], np.asarray(old_names, dtype=object)[rows["name_id"]])):
        raise ValueError("the cached rows are not the first rows of the asked row list: use a new cache folder")
    if P.n > n0 and int(P.row_day[n0]) <= int(rows["days"][-1]):
        raise ValueError("new rows fall inside the cached dates: use a new cache folder")
    return n0


def _sub_panel(P: pnl.Panel, r0: int) -> pnl.Panel:
    return P if r0 == 0 else pnl.Panel(P.row_day[r0:], P.names[P.row_name[r0:]], P.threads)


def _merge_fps(old: list, new: list, years_new: set[int]) -> list:
    names_new = {r[0] for r in new}
    keep = [r for r in old if r[0] not in names_new and _year_of(r[0]) is not None and _year_of(r[0]) not in years_new]
    return sorted(keep + new, key=lambda r: r[0])


def _col_path(cache: str, key: str, bits: int) -> str:
    return os.path.join(cache, "cols", f"{key}.b{bits}.shc")


def _write_cols4(cache: str, P: pnl.Panel, r0: int, keys: list[str], cols_old: dict, o: dict, fps: dict, years: set[int]):
    nb = (P.n + 1) // 2
    mms, ptrs = [], []
    for k in keys:
        old = cols_old.get(k)
        old_fp = old["meta"]["fingerprints"] if old is not None else []
        mm = _create(_col_path(cache, k, 4) + ".tmp", "col", {"key": k, "n": P.n, "bits": 4,
                     "fingerprints": _merge_fps(old_fp, fps[k], years)}, {"codes": (np.uint8, (nb,))})
        if r0 > 0:
            mm["codes"][: r0 // 2] = old["codes"][: r0 // 2]
            if r0 & 1:
                mm["codes"][r0 // 2] = old["codes"][r0 // 2] & 15
        mms.append(mm)
        ptrs.append(mm["codes"].ctypes.data)
    arr = (ctypes.c_void_p * len(keys))(*ptrs)
    pnl.check(pnl._l().shira_panel_cols4_from_rows(o["codes"].ctypes.data, P.n - r0, len(keys), r0, arr, P.threads),
              "shira_panel_cols4_from_rows")
    for k, mm in zip(keys, mms):
        _finish(_col_path(cache, k, 4), mm)


def _write_cols8(cache: str, P: pnl.Panel, r0: int, keys: list[str], cols_old: dict, o: dict, fps: dict, years: set[int]):
    h, K = pnl._l(), len(keys)
    mms = []
    for j, k in enumerate(keys):
        old = cols_old.get(k)
        old_fp = old["meta"]["fingerprints"] if old is not None else []
        mm = _create(_col_path(cache, k, 8) + ".tmp", "col", {"key": k, "n": P.n, "bits": 8,
                     "fingerprints": _merge_fps(old_fp, fps[k], years)},
                     {"z": (np.float32, (P.n,)), "codes": (np.uint8, (P.n,)), "cut_values": (np.float32, (pnl.MAX_BIN,)),
                      "cut_min": (np.float32, (1,))})
        if r0 > 0:
            mm["z"][:r0] = old["z"][:r0]
        mm["z"][r0:] = o["z"][:, j]
        mms.append(mm)
    zs = (ctypes.c_void_p * K)(*[m["z"].ctypes.data for m in mms])
    cs = (ctypes.c_void_p * K)(*[m["codes"].ctypes.data for m in mms])
    ptrs, mins = np.zeros(K + 1, dtype=np.uint32), np.zeros(K, dtype=np.float32)
    vals = np.zeros(K * pnl.MAX_BIN, dtype=np.float32)
    pnl.check(h.shira_xgb_cuts_colptrs(zs, P.n, K, pnl.MAX_BIN, P.threads, ptrs.ctypes.data, vals.ctypes.data,
                                       mins.ctypes.data), "shira_xgb_cuts_colptrs")
    pnl.check(h.shira_xgb_bin_colptrs_c8(zs, P.n, K, ptrs.ctypes.data, vals.ctypes.data, P.threads, cs),
              "shira_xgb_bin_colptrs_c8")
    for j, (k, mm) in enumerate(zip(keys, mms)):
        a, b = int(ptrs[j]), int(ptrs[j + 1])
        mm["cut_values"][: b - a] = vals[a:b]
        mm["cut_min"][0] = mins[j]
        mm["_meta"]["ncuts"] = b - a
        _finish(_col_path(cache, k, 8), mm)


def _rebuild_group(cache: str, store: str, P: pnl.Panel, r0: int, keys: list, cols_old: dict, bits: int,
                   block: int) -> int:
    Ps = _sub_panel(P, r0)
    R = pnl.StoreReader(Ps, store)
    o = pnl.build(Ps, len(keys), (R, list(keys)), raw=False, z=bits == 8, codes=bits == 4, bits=bits, block=block)
    years = _years(Ps.days)
    ids = [pnl.feature(k)["id"] for k in keys]
    (_write_cols4 if bits == 4 else _write_cols8)(cache, P, r0, ids, cols_old, o, R.fps, years)
    opened = R.files_opened
    R.close()
    return opened


def _rebuild_target(cache: str, store: str, P: pnl.Panel, r0: int, key: str, old: dict | None) -> int:
    Ps = _sub_panel(P, r0)
    R = pnl.StoreReader(Ps, store)
    blk = np.empty((Ps.n, 1))
    placed, dups = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    R.read([key], blk, placed, dups)
    pnl.check(pnl._l().shira_panel_raw_out(blk.ctypes.data, Ps.n, 1, 1, None, 1, 0, Ps.threads), "shira_panel_raw_out")
    tail = Ps.rank_target(blk[:, 0])
    old_fp = old["meta"]["fingerprints"] if old is not None else []
    path = os.path.join(cache, "targets", f"{key}.sht")
    mm = _create(path + ".tmp", "target", {"key": key, "n": P.n,
                 "fingerprints": _merge_fps(old_fp, R.fps[key], _years(Ps.days))}, {"y_fit": (np.float64, (P.n,))})
    if r0 > 0:
        mm["y_fit"][:r0] = old["y_fit"][:r0]
    mm["y_fit"][r0:] = tail
    _finish(path, mm)
    opened = R.files_opened
    R.close()
    return opened


def _write_rows(cache: str, P: pnl.Panel) -> None:
    path = os.path.join(cache, "rows.shr")
    mm = _create(path + ".tmp", "rows", {"n": P.n, "names": [str(s) for s in P.names]},
                 {"days": (np.int32, (P.n,)), "name_id": (np.int32, (P.n,))})
    mm["days"][:], mm["name_id"][:] = P.row_day, P.row_name
    _finish(path, mm)


def _col_stamps(cache: str, keys: list[str], bits: int) -> list:
    out = []
    for k in keys:
        st = os.stat(_col_path(cache, k, bits))
        out.append([st.st_size, st.st_mtime_ns])
    return out


def _mat_result(mm: dict, bits: int, K: int) -> dict:
    if bits == 4:
        return {"codes": mm["codes"], "coded": {"bits": 4, "cols": K, "table": 1, "missing": 8},
                "nbf": np.full(K, 16, np.int32)}
    nc = np.asarray(mm["ncuts"]) if "ncuts" in mm else np.zeros(K, np.int32)
    return {"codes": mm["codes"], "coded": {"bits": 8, "cols": K, "table": 0, "missing": -1}, "nbf": nc,
            "cuts": {"ptrs": np.concatenate([[0], np.cumsum(nc)]).astype(np.uint32),
                     "values": np.asarray(mm["cut_values"]) if "cut_values" in mm else np.empty(0, np.float32),
                     "min": np.asarray(mm["cut_min"]) if "cut_min" in mm else np.empty(0, np.float32)}}


def _assemble(cache: str, P: pnl.Panel, keys: list[str], bits: int) -> dict:
    K, path = len(keys), os.path.join(cache, f"assembled.b{bits}.shm")
    stamps = _col_stamps(cache, keys, bits)
    old = _open(path)
    if old is not None and old["meta"]["keys"] == keys and int(old["meta"]["n"]) == P.n and old["meta"]["stamps"] == stamps:
        return _mat_result(old, bits, K)
    del old
    cols = [_open(_col_path(cache, k, bits)) for k in keys]
    arr = (ctypes.c_void_p * K)(*[c["codes"].ctypes.data for c in cols])
    meta = {"n": P.n, "bits": bits, "keys": list(keys), "stamps": stamps}
    if bits == 4:
        mm = _create(path + ".tmp", "mat", meta, {"codes": (np.uint8, (P.n, (K + 1) // 2))})
        pnl.check(pnl._l().shira_panel_rows4_from_cols(arr, P.n, K, mm["codes"].ctypes.data, P.threads),
                  "shira_panel_rows4_from_cols")
    else:
        nc = np.array([int(c["meta"]["ncuts"]) for c in cols], dtype=np.int32)
        values = np.concatenate([np.asarray(c["cut_values"])[: int(c["meta"]["ncuts"])] for c in cols])
        mins = np.concatenate([np.asarray(c["cut_min"]) for c in cols])
        mm = _create(path + ".tmp", "mat", meta, {"codes": (np.uint8, (P.n, K)), "ncuts": (np.int32, (K,)),
                                                  "cut_values": (values.dtype, values.shape),
                                                  "cut_min": (mins.dtype, mins.shape)})
        pnl.check(pnl._l().shira_panel_rows8_from_cols(arr, P.n, K, mm["codes"].ctypes.data, P.threads),
                  "shira_panel_rows8_from_cols")
        mm["ncuts"][:] = nc
        if values.size:
            mm["cut_values"][:] = values
        if mins.size:
            mm["cut_min"][:] = mins
    del cols, arr
    _finish(path, mm)
    del mm
    return _mat_result(_open(path), bits, K)


def load(cache: str, store: str, P: pnl.Panel, keys: list, target_key: str, bits: int, block: int = 8) -> dict:
    t0 = time.perf_counter()
    fs = [pnl.feature(k) for k in keys]
    ids = [f["id"] for f in fs]
    assert bits in (4, 8) and len(keys) >= 1 and len(set(ids)) == len(ids), "features asked twice or none"
    for sub in ("cols", "targets"):
        os.makedirs(os.path.join(cache, sub), exist_ok=True)
    rows_old = _open(os.path.join(cache, "rows.shr"))
    _check_rows(P, rows_old)
    signals = os.path.join(store, "signals")
    cols_old = {f["id"]: _open(_col_path(cache, f["id"], bits)) for f in fs}
    memo: dict = {}
    starts = {f["id"]: _start_row(P, signals, f, cols_old[f["id"]], memo) for f in fs}
    groups: dict[int, list] = {}
    for k, f in zip(keys, fs):
        if starts[f["id"]] < P.n:
            groups.setdefault(starts[f["id"]], []).append(k)
    opened = 0
    for r0 in sorted(groups):
        opened += _rebuild_group(cache, store, P, r0, groups[r0], cols_old, bits, block)
    tpath = os.path.join(cache, "targets", f"{target_key}.sht")
    t_old = _open(tpath)
    t0r = _start_row(P, signals, pnl.feature(target_key), t_old, memo)
    if t0r < P.n:
        opened += _rebuild_target(cache, store, P, t0r, target_key, t_old)
    if rows_old is None or int(rows_old["meta"]["n"]) < P.n:
        _write_rows(cache, P)
    out = _assemble(cache, P, ids, bits)
    read = [k for k in ids if starts[k] < P.n] + ([target_key] if t0r < P.n else [])
    state = "unchanged" if not read and rows_old is not None and int(rows_old["meta"]["n"]) == P.n else (
        "fresh" if rows_old is None else "updated")
    out |= {"y_fit": _open(tpath)["y_fit"], "days": P.row_day, "name_id": P.row_name, "names": P.names,
            "report": {"state": state, "keys_read": read, "start_rows": {k: starts[k] for k in read if k in starts},
                       "files_opened": opened, "seconds": round(time.perf_counter() - t0, 3)}}
    return out


RAW_BLOCK = 8


def _raw_path(cache: str, key: str) -> str:
    return os.path.join(cache, "cols", f"{key}.raw.shc")


def _day_of_row(P: pnl.Panel, r: int) -> int:
    return P.nd if r >= P.n else int(np.searchsorted(P.days, P.row_day[r]))


def _names_upto(P: pnl.Panel, n_c: int, memo: dict) -> np.ndarray:
    if ("names", n_c) not in memo:
        have = np.zeros(P.nn, dtype=bool)
        have[P.row_name[:n_c]] = True
        memo[("names", n_c)] = have
    return memo[("names", n_c)]


def _raw_start(P: pnl.Panel, signals: str, key: str, col: dict | None, memo: dict) -> int:
    if col is None:
        return 0
    if int(col["meta"]["loose"]) > 0 or int(col["meta"]["timestamp"]) > 0:
        return 0
    return _start_row(P, signals, pnl.feature(key), col, memo)


def _count_pass(store: str, P: pnl.Panel, new: np.ndarray, d0: int, keys: list[str]) -> dict:
    names = P.names[new]
    days = P.days[:d0].astype(np.int32)
    fake = SimpleNamespace(names=names, days=days, nn=int(names.size), nd=int(d0), n=1, threads=P.threads,
                           rowmap=np.full(int(d0) * int(names.size), -1, dtype=np.int32))
    R = pnl.StoreReader(fake, store)
    blk = np.empty((1, len(keys)))
    placed, dups = np.zeros(len(keys), dtype=np.int64), np.zeros(len(keys), dtype=np.int64)
    starts = np.zeros(d0 + 1, dtype=np.int64)
    starts[-1] = 1
    try:
        out = R.read_counts(list(keys), blk, placed, dups, starts)
    finally:
        R.close()
    assert int(placed.sum()) == 0 and int(out["on_row"].sum()) == 0, "a count-only pass placed a row"
    return out


def _write_raw(cache: str, P: pnl.Panel, r0: int, keys: list[str], cols_old: dict, raw: np.ndarray, cnt: dict,
               fps: dict, years: set[int], delta: dict | None, memo: dict) -> None:
    d0 = _day_of_row(P, r0)
    for j, k in enumerate(keys):
        old = cols_old.get(k)
        old_fp = old["meta"]["fingerprints"] if old is not None else []
        mm = _create(_raw_path(cache, k) + ".tmp", "raw",
                     {"key": k, "n": P.n, "nd": P.nd, "fingerprints": _merge_fps(old_fp, fps[k], years),
                      "loose": int(cnt["loose"][j]), "timestamp": int(cnt["timestamp"][j])},
                     {"raw": (np.float32, (P.n,)), "placed": (np.int32, (P.nd,)), "dups": (np.int32, (P.nd,)),
                      "matched": (np.int32, (P.nd,))})
        if r0 > 0:
            assert old is not None and int(old["meta"]["n"]) >= r0
            mm["raw"][:r0] = old["raw"][:r0]
            for a in ("placed", "dups", "matched"):
                mm[a][:d0] = old[a][:d0]
            if delta is not None:
                mm["matched"][:d0] += delta["matched"][j]
        mm["raw"][r0:] = raw[:, j]
        mm["placed"][d0:], mm["dups"][d0:], mm["matched"][d0:] = cnt["on_row"][j], cnt["repeats"][j], cnt["matched"][j]
        _finish(_raw_path(cache, k), mm)


def _rebuild_raw(cache: str, store: str, P: pnl.Panel, r0: int, keys: list[str], cols_old: dict, memo: dict) -> int:
    Ps = P if r0 == 0 else pnl.Panel(P.row_day[r0:], P.row_name[r0:], P.threads, name_list=P.names)
    d0 = _day_of_row(P, r0)
    assert Ps.n == P.n - r0 and Ps.nd == P.nd - d0
    years = _years(Ps.days)
    opened = 0
    for b0 in range(0, len(keys), RAW_BLOCK):
        ks = keys[b0:b0 + RAW_BLOCK]
        R = pnl.StoreReader(Ps, store)
        try:
            blk = np.empty((Ps.n, len(ks)))
            placed, dups = np.zeros(len(ks), dtype=np.int64), np.zeros(len(ks), dtype=np.int64)
            cnt = R.read_counts(list(ks), blk, placed, dups, Ps.starts)
            raw = np.empty((Ps.n, len(ks)), dtype=np.float32)
            pnl.check(pnl._l().shira_panel_raw_out(blk.ctypes.data, Ps.n, len(ks), len(ks), raw.ctypes.data, len(ks), 0,
                                                   Ps.threads), "shira_panel_raw_out")
            fps = dict(R.fps)
            opened += R.files_opened
        finally:
            R.close()
        delta = None
        if r0 > 0 and d0 > 0:
            delta = {"matched": np.zeros((len(ks), d0), dtype=np.int32)}
            by_nc: dict[int, list[int]] = {}
            for j, k in enumerate(ks):
                by_nc.setdefault(int(cols_old[k]["meta"]["n"]), []).append(j)
            for n_c, js in by_nc.items():
                new = np.flatnonzero(~_names_upto(P, n_c, memo))
                if new.size == 0:
                    continue
                got = _count_pass(store, P, new, d0, [ks[j] for j in js])
                for q, j in enumerate(js):
                    delta["matched"][j] = got["matched"][q]
                    cnt["loose"][j] += got["loose"][q]
                    cnt["timestamp"][j] = max(int(cnt["timestamp"][j]), int(got["timestamp"][q]))
        _write_raw(cache, P, r0, list(ks), cols_old, raw, cnt, fps, years, delta, memo)
    return opened


def decision(placed: int, dups: int, matched: int, loose: int, timestamp: int) -> str:
    if dups > 0 or loose > 0 or timestamp > 0:
        return "house"
    return "placed" if placed > 0 else ("nan" if matched > 0 else "drop")


def load_raw(cache: str, store: str, P: pnl.Panel, keys: list[str], into: np.ndarray | None = None,
             order: np.ndarray | None = None) -> dict:
    t0 = time.perf_counter()
    fs = [pnl.feature(k) for k in keys]
    assert len(keys) >= 1 and len(set(keys)) == len(keys), "keys asked twice or none"
    assert all(f["id"] == k for f, k in zip(fs, keys)), "load_raw takes plain keys (no lag / as-of / window / xs)"
    os.makedirs(os.path.join(cache, "cols"), exist_ok=True)
    rows_old = _open(os.path.join(cache, "rows.shr"))
    _check_rows(P, rows_old)
    signals = os.path.join(store, "signals")
    cols_old = {k: _open(_raw_path(cache, k)) for k in keys}
    memo: dict = {}
    starts = {k: _raw_start(P, signals, k, cols_old[k], memo) for k in keys}
    groups: dict[int, list] = {}
    for k in keys:
        if starts[k] < P.n:
            groups.setdefault(starts[k], []).append(k)
    opened = 0
    for r0 in sorted(groups):
        opened += _rebuild_raw(cache, store, P, r0, groups[r0], cols_old, memo)
    if rows_old is None or int(rows_old["meta"]["n"]) < P.n:
        _write_rows(cache, P)
    del cols_old
    cols = {k: _open(_raw_path(cache, k)) for k in keys}
    out: dict = {"cols": {k: c["raw"] for k, c in cols.items()}}
    for a in ("placed", "dups", "matched"):
        out[a] = {k: int(np.asarray(c[a], dtype=np.int64).sum()) for k, c in cols.items()}
    out["loose"] = {k: int(c["meta"]["loose"]) for k, c in cols.items()}
    out["timestamp"] = {k: int(c["meta"]["timestamp"]) for k, c in cols.items()}
    out["decision"] = {k: decision(out["placed"][k], out["dups"][k], out["matched"][k], out["loose"][k],
                                   out["timestamp"][k]) for k in keys}
    if into is not None:
        assert into.shape[1] == len(keys), "into: one column per key"
        pnl.rows_f32_from_cols([np.asarray(out["cols"][k]) for k in keys], P.n, into, 0, order, P.threads)
    read = [k for k in keys if starts[k] < P.n]
    state = "unchanged" if not read and rows_old is not None and int(rows_old["meta"]["n"]) == P.n else (
        "fresh" if rows_old is None else "updated")
    out["report"] = {"state": state, "keys_read": read, "start_rows": {k: starts[k] for k in read},
                     "files_opened": opened, "seconds": round(time.perf_counter() - t0, 3)}
    return out
