from __future__ import annotations

import time

import numpy as np

from . import panel as _pnl

_EPOCH = np.datetime64("1970-01-01", "D")


def _col(x) -> np.ndarray:
    return x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)


def _steps(times) -> np.ndarray:
    t = _col(times)
    if t.dtype.kind in "iu":
        assert t.size > 0 and int(t.min()) >= -(2**31) and int(t.max()) < 2**31, "integer time steps must fit int32"
        return t.astype(np.int32)
    if t.dtype.kind != "M":
        t = np.asarray(t.tolist(), dtype="datetime64[D]")
    assert not bool(np.isnat(t).any()), "a row has no time"
    return (t.astype("datetime64[D]") - _EPOCH).astype(np.int32)


def _ids(ids) -> np.ndarray:
    a = _col(ids)
    if a.dtype.kind in "iu":
        return a.astype(str)
    assert a.dtype.kind in "OUS", "ids must be text or integers"
    return a if a.dtype.kind in "OU" else a.astype(str)


def _columns(values, columns) -> tuple[list[str], list]:
    if isinstance(values, np.ndarray):
        assert values.ndim == 2, "a values array is rows x features"
        names = list(columns) if columns is not None else [f"f{j}" for j in range(values.shape[1])]
        assert len(names) == values.shape[1], "one name per value column"
        return names, [lambda j=j: values[:, j] for j in range(values.shape[1])]
    names = list(columns) if columns is not None else [str(c) for c in (values.keys() if isinstance(values, dict)
                                                                         else values.columns)]
    assert len(names) >= 1 and len(set(names)) == len(names), "value column names must be distinct"
    return names, [lambda c=c: _col(values[c]) for c in names]


def from_table(ids, times, values, target=None, columns: list[str] | None = None, bits: int | None = None,
               threads: int | None = None, block: int = 8) -> dict:
    t0 = time.perf_counter()
    steps, names = _steps(times), _ids(ids)
    assert steps.ndim == 1 and steps.shape == names.shape and steps.size > 0, "one id and one time per row"
    feats, getters = _columns(values, columns)
    P = _pnl.Panel(steps, names, threads)
    bits = (8 if _pnl.exact_mode() else 4) if bits is None else bits
    nid = np.ascontiguousarray(P.row_name[P.order], dtype=np.int32)
    did = np.searchsorted(P.days, steps).astype(np.int32)

    def feed(k: int):
        v = np.ascontiguousarray(getters[k](), dtype=np.float64)
        assert v.shape == (P.n,), f"value column {feats[k]!r} has {v.shape} values for {P.n} rows"
        return nid, did, v

    o = _pnl.build(P, len(feats), feed, raw=False, z=False, codes=True, bits=bits, block=block)
    y_fit = None
    if target is not None:
        y = np.ascontiguousarray(_col(target), dtype=np.float64)
        assert y.shape == (P.n,), "one target value per row"
        y_panel = np.empty(P.n, dtype=np.float64)
        y_panel[P.order] = y
        y_panel[~np.isfinite(y_panel)] = np.nan
        y_fit = P.rank_target(y_panel)
    out = {"codes": o["codes"], "coded": o["coded"], "y_fit": y_fit, "days": P.row_day, "name_id": P.row_name,
           "names": P.names, "features": feats, "order": P.order,
           "report": {"state": "built", "files_opened": 0, "seconds": round(time.perf_counter() - t0, 3)}}
    if bits == 4:
        out["nbf"] = np.full(len(feats), 16, dtype=np.int32)
    else:
        out["nbf"] = np.diff(o["cuts"]["ptrs"]).astype(np.int32)
        out["cuts"] = o["cuts"]
    return out
