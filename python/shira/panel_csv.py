from __future__ import annotations

import csv
import ctypes
import re

import numpy as np

from ._lib import lib

_P, _I32, _I64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
_DONE: list[bool] = []
_DATE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}")


def _l() -> ctypes.CDLL:
    h = lib()
    if not _DONE:
        h.shira_csv_count.argtypes, h.shira_csv_count.restype = [_P, _I64, _I64, _I32], _I64
        h.shira_csv_parse.argtypes = [_P, _I64, _I64, _I32, _I32, _P, _I32, _I32, _I64, _I32, _P, _P, _P, _P,
                                      ctypes.c_char_p, _I32]
        h.shira_csv_parse.restype = ctypes.c_int
        h.shira_csv_intern.argtypes, h.shira_csv_intern.restype = [_P, _P, _P, _I64, _P, _P, _I64], _I64
        _DONE.append(True)
    return h


def _threads(threads: int | None) -> int:
    if threads is not None:
        return int(threads)
    from . import _threads as th
    budget = th.env_budget()
    return int(min(budget, th.performance_cores() or budget))


def _first_fields(buf: np.ndarray, start: int, delimiter: str) -> tuple[list[str], int]:
    stop = min(buf.size, start + (1 << 20))
    chunk = buf[start:stop].tobytes()
    nl = chunk.find(b"\n")
    assert nl >= 0 or stop == buf.size, "a line longer than 1 MB"
    line = chunk if nl < 0 else chunk[:nl]
    text = line.decode("utf-8-sig").rstrip("\r")
    return next(csv.reader([text], delimiter=delimiter)), start + (len(line) if nl < 0 else nl + 1)


def read_csv(path: str, id_col: str, time_col: str, value_cols: list[str] | None = None, delimiter: str = ",",
             threads: int | None = None) -> dict:
    assert len(delimiter) == 1 and delimiter not in '"\n\r', "the delimiter is one character"
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    assert buf.size > 0, f"{path} is empty"
    header, body = _first_fields(buf, 0, delimiter)
    assert len(set(header)) == len(header), f"{path}: the header repeats a column name"
    assert id_col in header and time_col in header and id_col != time_col, f"{path}: no column {id_col!r} / {time_col!r}"
    cols = [c for c in header if c not in (id_col, time_col)] if value_cols is None else list(value_cols)
    missing = [c for c in cols if c not in header or c in (id_col, time_col)]
    assert not missing and len(set(cols)) == len(cols), f"{path}: bad value columns {missing[:5]}"
    roles = np.full(len(header), -1, dtype=np.int32)
    roles[header.index(id_col)], roles[header.index(time_col)] = -2, -3
    for k, c in enumerate(cols):
        roles[header.index(c)] = k
    th, h = _threads(threads), _l()
    n = int(h.shira_csv_count(buf.ctypes.data, buf.size, body, th))
    assert n > 0, f"{path}: no data rows"
    first, _ = _first_fields(buf, body, delimiter)
    assert len(first) == len(header), f"{path}: data row 1 has {len(first)} fields, the header has {len(header)}"
    tfield = first[header.index(time_col)]
    is_date = bool(_DATE.match(tfield))
    assert is_date or re.fullmatch(r"\s*-?\d+\s*", tfield), f"{path}: the time {tfield!r} is not YYYY-MM-DD or a whole number"
    id_off, id_len = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int32)
    times, vals = np.empty(n, dtype=np.int32), np.empty((n, len(cols)), dtype=np.float64)
    err = ctypes.create_string_buffer(256)
    rc = h.shira_csv_parse(buf.ctypes.data, buf.size, body, ord(delimiter), len(header), roles.ctypes.data, len(cols),
                           int(is_date), n, th, id_off.ctypes.data, id_len.ctypes.data, times.ctypes.data,
                           vals.ctypes.data if len(cols) else None, err, 256)
    if rc != 0:
        raise ValueError(f"{path}: {err.value.decode(errors='replace') or 'bad arguments'} (shira_csv_parse rc={rc})")
    id_no, first_row = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int64)
    k = int(h.shira_csv_intern(buf.ctypes.data, id_off.ctypes.data, id_len.ctypes.data, n, id_no.ctypes.data,
                               first_row.ctypes.data, n))
    assert k > 0, f"shira_csv_intern rc={k}"
    distinct = np.array([buf[int(id_off[r]):int(id_off[r]) + int(id_len[r])].tobytes().decode("utf-8")
                         for r in first_row[:k]], dtype=object)
    return {"ids": distinct[id_no], "times": times, "time_is_date": is_date, "values": vals, "columns": cols, "rows": n}


def from_csv(path: str, id_col: str, time_col: str, value_cols: list[str] | None = None, target_col: str | None = None,
             delimiter: str = ",", bits: int | None = None, threads: int | None = None, block: int = 8) -> dict:
    from . import panel_mem
    t = read_csv(path, id_col, time_col, value_cols, delimiter, threads)
    cols, X, y = list(t["columns"]), t["values"], None
    if target_col is not None:
        assert target_col in cols, f"{path}: no target column {target_col!r} among the value columns"
        j = cols.index(target_col)
        y = np.ascontiguousarray(X[:, j])
        keep = [i for i in range(len(cols)) if i != j]
        X, cols = np.ascontiguousarray(X[:, keep]), [cols[i] for i in keep]
    assert len(cols) >= 1, f"{path}: no feature column"
    return panel_mem.from_table(t["ids"], t["times"], X, target=y, columns=cols, bits=bits, threads=threads, block=block)
