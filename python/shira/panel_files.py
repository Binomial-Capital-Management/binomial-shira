from __future__ import annotations

import os

import numpy as np

from . import panel as _pnl


def _file_list(paths) -> list[str]:
    if isinstance(paths, (list, tuple)):
        return [str(p) for p in paths]
    p = str(paths)
    if os.path.isdir(p):
        return sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".parquet"))
    assert os.path.exists(p), f"no such file: {p}"
    return [p]


class FileReader(_pnl.StoreReader):

    def __init__(self, panel: _pnl.Panel, files: dict, id_col: str, time_col: str):
        super().__init__(panel, os.sep)
        for name in (id_col, time_col):
            assert name and not any(ch in name for ch in "\x01\x1f\n"), f"bad column name {name!r}"
        self.map, self.id_col, self.time_col = files, id_col, time_col
        self.dir = os.path.commonpath([os.path.dirname(f) for fs in files.values() for f in fs] or [os.sep])

    def files(self, key) -> bytes:
        f = key if isinstance(key, dict) and "id" in key else _pnl.feature(key)
        col = f["key"]
        assert not any(ch in col for ch in "\x01\x1f\n"), f"bad column name {col!r}"
        listed = self.map[col] if col in self.map else self.map[None]
        head = f"\x01{self.id_col}\x1f{self.time_col}\x1f{col}"
        return "\n".join([head] + listed).encode()


def load(paths, id_col: str, time_col: str, value_cols: list, days=None, names=None, target_col: str | None = None,
         bits: int | None = None, threads: int | None = None, block: int = 32) -> dict:
    import time
    t0 = time.perf_counter()
    if isinstance(paths, dict):
        files = {str(k): _file_list(v) for k, v in paths.items()}
    else:
        files = {None: _file_list(paths)}
    assert days is not None and names is not None, "give the panel's rows: days and names"
    P = _pnl.Panel(np.asarray(days, dtype=np.int32), np.asarray(names).astype(str), threads)
    bits = (8 if _pnl.exact_mode() else 4) if bits is None else bits
    ids = [_pnl.feature(k)["id"] for k in value_cols]
    assert len(set(ids)) == len(ids) and ids, "features asked twice or none"
    R = FileReader(P, files, id_col, time_col)
    o = _pnl.build(P, len(value_cols), (R, list(value_cols)), raw=False, z=False, codes=True, bits=bits, block=block)
    y = None
    if target_col is not None:
        blk = np.empty((P.n, 1))
        R.read([target_col], blk, np.zeros(1, np.int64), np.zeros(1, np.int64))
        _pnl.check(_pnl._l().shira_panel_raw_out(blk.ctypes.data, P.n, 1, 1, None, 1, 0, P.threads), "shira_panel_raw_out")
        y = P.rank_target(blk[:, 0])
    opened = R.files_opened
    R.close()
    out = {"codes": o["codes"], "coded": o["coded"], "y_fit": y, "days": P.row_day, "name_id": P.row_name,
           "names": P.names, "report": {"state": "built", "files_opened": opened,
                                        "seconds": round(time.perf_counter() - t0, 3)}}
    if bits == 4:
        out["nbf"] = np.full(len(value_cols), 16, dtype=np.int32)
    else:
        out["nbf"] = np.diff(o["cuts"]["ptrs"]).astype(np.int32)
        out["cuts"] = o["cuts"]
    return out
