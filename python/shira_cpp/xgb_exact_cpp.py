from __future__ import annotations

import ctypes

import numpy as np

from .binning_cpp import _check, _lib as _blib, _ptr

_P = ctypes.c_void_p
_I32, _I64, _F = ctypes.c_int32, ctypes.c_int64, ctypes.c_float
OBJ = {"reg:squarederror": 0, "reg:logistic": 1, "binary:logistic": 1, "binary:logitraw": 2, "count:poisson": 3}
_REG: list[int] = []


def _lib() -> ctypes.CDLL:
    lib = _blib()
    if not _REG:
        lib.shira_xgb_exact_train.argtypes = [_P, _P, _P, _I64, _I32, _I32, _F, _F, _I32, _I32, _F, _F, _F, _F, _F,
                                              _I32, _I32, _P, _P, _P, _P, _P, _P, _P]
        lib.shira_xgb_exact_train.restype = ctypes.c_int
        _REG.append(1)
    return lib


def exact_train(x: np.ndarray, y: np.ndarray, weight: np.ndarray | None, objective: str, base_margin: float,
                max_delta_step: float, rounds: int, max_depth: int, eta: float, reg_lambda: float, reg_alpha: float,
                min_child_weight: float, threads: int, tree_max_delta_step: float = 0.0) -> dict:
    xr = np.ascontiguousarray(x, dtype=np.float32)
    n, nf = xr.shape
    yy = np.ascontiguousarray(y, dtype=np.float32)
    ww = None if weight is None else np.ascontiguousarray(weight, dtype=np.float32)
    assert yy.shape == (n,) and (ww is None or ww.shape == (n,)) and objective in OBJ and rounds >= 1
    maxn = 2 ** (int(max_depth) + 1) - 1
    out = {"nodes": np.zeros((rounds, maxn, 5), dtype=np.int32)}
    for k in ("cond", "leaf", "bw", "gain", "cover"):
        out[k] = np.zeros((rounds, maxn), dtype=np.float32)
    out["count"] = np.zeros(rounds, dtype=np.int32)
    _check(_lib().shira_xgb_exact_train(_ptr(xr), _ptr(yy), None if ww is None else _ptr(ww), n, nf, OBJ[objective],
                                         float(base_margin), float(max_delta_step), int(rounds), int(max_depth),
                                         float(eta), float(reg_lambda), float(reg_alpha), float(min_child_weight),
                                         float(tree_max_delta_step), int(threads), maxn, _ptr(out["nodes"]), _ptr(out["cond"]), _ptr(out["leaf"]),
                                         _ptr(out["bw"]), _ptr(out["gain"]), _ptr(out["cover"]), _ptr(out["count"])),
           "shira_xgb_exact_train")
    return out
