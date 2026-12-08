from __future__ import annotations

import ctypes
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .binning_cpp import _check, _lib as _blib, _ptr

_P = ctypes.c_void_p
_I32, _I64, _D = ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_REG: list[int] = []


def _lib() -> ctypes.CDLL:
    lib = _blib()
    if not _REG:
        lib.shira_cat_leaf_ids.argtypes = [_P, _I64, _I32, _P, _P, _P, _I32, _I32, _I32, _I32, _P]
        lib.shira_cat_leaf_ids.restype = ctypes.c_int
        lib.shira_cat_window.argtypes = [_P, _I32, _I64, _I64, _P, _I32, _I32, _P, _P, _D, _D, _D, _I32, _P, _P]
        lib.shira_cat_window.restype = ctypes.c_int
        lib.shira_cat_rows.argtypes = [_P, _I32, _I64, _I64, _I64, _I32, _I32, _P, _D, _I32, _P]
        lib.shira_cat_rows.restype = ctypes.c_int
        _REG.append(1)
    return lib


def model_doc(model: Any) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.json"
        model.save_model(str(path), format="json")
        doc = json.loads(path.read_text())
    assert "oblivious_trees" in doc and len(doc["oblivious_trees"]) >= 1, "a symmetric-tree model with trees"
    return doc


def shapes(doc: dict, F: int, nan_mode: str = "Min") -> tuple[list, list, np.ndarray, np.ndarray, np.ndarray]:
    borders = [np.zeros(0, np.float32) for _ in range(F)]
    high = [nan_mode == "Max"] * F
    for ff in doc.get("features_info", {}).get("float_features", []):
        f = int(ff["feature_index"])
        assert 0 <= f < F, f"feature {f} of {F}"
        borders[f] = np.asarray(ff.get("borders", []), dtype=np.float32)
        assert bool(np.all(np.diff(borders[f]) > 0)), "borders not increasing"
        if "nan_value_treatment" in ff:
            high[f] = ff["nan_value_treatment"] == "AsTrue"
    trees = doc["oblivious_trees"]
    D = max(1, max(len(t["splits"]) for t in trees))
    sf = np.zeros((len(trees), D), np.int32)
    sc = np.zeros((len(trees), D), np.int32)
    depth = np.zeros(len(trees), np.int32)
    for t, tr in enumerate(trees):
        assert all("float_feature_index" in s for s in tr["splits"]), "one-hot / CTR (categorical) splits"
        assert len(tr["splits"]) >= 1, "a tree without splits"
        depth[t] = len(tr["splits"])
        for d, s in enumerate(tr["splits"]):
            f, b = int(s["float_feature_index"]), np.float32(s["border"])
            j = int(np.searchsorted(borders[f], b))
            assert j < borders[f].size and borders[f][j] == b, f"tree {t}: border {b} of feature {f} not in its borders"
            sf[t, d], sc[t, d] = f, j
    return borders, high, sf, sc, depth


def codes(Xf: np.ndarray, borders: list, high: list, nthread: int = 1) -> np.ndarray:
    assert Xf.ndim == 2 and Xf.dtype == np.float32 and Xf.shape[1] == len(borders)
    assert all(b.size < 65536 for b in borders)
    out = np.zeros(Xf.shape, dtype=np.uint16)

    def one(f: int) -> None:
        col = Xf[:, f]
        c = np.searchsorted(borders[f], col, side="left")
        if not high[f]:
            c[np.isnan(col)] = 0
        out[:, f] = c

    with ThreadPoolExecutor(max_workers=max(1, min(int(nthread), Xf.shape[1]))) as ex:
        list(ex.map(one, range(Xf.shape[1])))
    return out


def leaf_ids(code: np.ndarray, sf: np.ndarray, sc: np.ndarray, depth: np.ndarray, nthread: int = 1) -> tuple[np.ndarray, np.ndarray]:
    c = np.ascontiguousarray(code, dtype=np.uint16)
    T, D = sf.shape
    assert c.ndim == 2 and sc.shape == (T, D) and depth.shape == (T,)
    dt = np.uint8 if int(depth.max()) <= 8 else np.uint16
    out = np.empty((T, c.shape[0]), dtype=dt)
    sfc, scc, dpc = (np.ascontiguousarray(a, dtype=np.int32) for a in (sf, sc, depth))
    _check(_lib().shira_cat_leaf_ids(_ptr(c), c.shape[0], c.shape[1], _ptr(sfc), _ptr(scc), _ptr(dpc), T, D, int(nthread),
                                     np.dtype(dt).itemsize, _ptr(out)), "shira_cat_leaf_ids")
    return out, (np.int32(1) << dpc).astype(np.int32)


def window(ids_all: np.ndarray, lo: int, hi: int, nleaves: np.ndarray, y: np.ndarray, a0: float, lr: float, l2: float,
           weight: np.ndarray | None = None, nthread: int = 1, approx: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    assert ids_all.ndim == 2 and ids_all.flags.c_contiguous and ids_all.dtype in (np.uint8, np.uint16)
    T, N = ids_all.shape
    assert 0 <= lo < hi <= N and l2 > 0.0
    n = hi - lo
    nl = np.ascontiguousarray(nleaves, dtype=np.int32)
    L = int(nl.max())
    yy = np.ascontiguousarray(y, dtype=np.float32)
    w = None if weight is None else np.ascontiguousarray(weight, dtype=np.float32)
    assert yy.shape == (n,) and (w is None or w.shape == (n,)) and nl.shape == (T,)
    leaf = np.zeros((T, L), dtype=np.float64)
    ap = np.empty(n, dtype=np.float64) if approx else None
    first = ctypes.c_void_p(ids_all.ctypes.data + lo * ids_all.itemsize)
    _check(_lib().shira_cat_window(first, ids_all.itemsize, N, n, _ptr(nl), T, L, _ptr(yy), _ptr(w), float(a0), float(lr),
                                   float(l2), int(nthread), _ptr(leaf), _ptr(ap)), "shira_cat_window")
    return leaf, ap


def rows(ids_all: np.ndarray, lo: int, hi: int, leaf: np.ndarray, bias: float, nthread: int = 1) -> np.ndarray:
    assert ids_all.ndim == 2 and ids_all.flags.c_contiguous and ids_all.dtype in (np.uint8, np.uint16)
    T, N = ids_all.shape
    lf = np.ascontiguousarray(leaf, dtype=np.float64)
    assert 0 <= lo < hi <= N and lf.ndim == 2 and lf.shape[0] == T
    out = np.empty(hi - lo, dtype=np.float64)
    _check(_lib().shira_cat_rows(_ptr(ids_all), ids_all.itemsize, N, lo, hi - lo, T, lf.shape[1], _ptr(lf), float(bias),
                                 int(nthread), _ptr(out)), "shira_cat_rows")
    return out
