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
        lib.shira_xgb_linear_exact.argtypes = [_P, _P, _P, _I64, _I32, _I32, _F, _F, _F, _F, _F, _I32, _I32, _I32, _P, _P]
        lib.shira_xgb_linear_exact.restype = ctypes.c_int
        lib.shira_xgb_linear_sums.argtypes = [_P, _I32, _F, _F, _F, _F, _I32, _P, _P]
        lib.shira_xgb_linear_sums.restype = ctypes.c_int
        _REG.append(1)
    return lib


def linear_exact(x_colmajor: np.ndarray, y: np.ndarray, weight: np.ndarray | None, objective: str, base_margin: float,
                 eta: float, reg_lambda: float, reg_alpha: float, max_delta_step: float, rounds: int, threads: int,
                 col_blocks: int) -> tuple[np.ndarray, float]:
    xc = np.asfortranarray(x_colmajor, dtype=np.float32)
    n, nf = xc.shape
    yy = np.ascontiguousarray(y, dtype=np.float32)
    ww = None if weight is None else np.ascontiguousarray(weight, dtype=np.float32)
    assert yy.shape == (n,) and (ww is None or ww.shape == (n,)) and objective in OBJ
    assert 1 <= col_blocks <= threads and rounds >= 1
    out_w, out_b = np.zeros(nf, dtype=np.float32), np.zeros(1, dtype=np.float32)
    _check(_lib().shira_xgb_linear_exact(_ptr(xc), _ptr(yy), None if ww is None else _ptr(ww), n, nf, OBJ[objective],
                                          float(base_margin), float(eta), float(reg_lambda), float(reg_alpha),
                                          float(max_delta_step), int(rounds), int(threads), int(col_blocks),
                                          _ptr(out_w), _ptr(out_b)), "shira_xgb_linear_exact")
    return out_w, float(out_b[0])


def linear_sums(totals: np.ndarray, nf: int, base_margin: float, eta: float, reg_lambda: float, reg_alpha: float,
                rounds: int) -> tuple[np.ndarray, float]:
    t = np.ascontiguousarray(totals, dtype=np.float64)
    assert t.ndim == 1 and t.size == 3 + 2 * nf + nf * nf and rounds >= 1
    out_w, out_b = np.zeros(nf, dtype=np.float32), np.zeros(1, dtype=np.float32)
    _check(_lib().shira_xgb_linear_sums(_ptr(t), nf, float(base_margin), float(eta), float(reg_lambda), float(reg_alpha),
                                         int(rounds), _ptr(out_w), _ptr(out_b)), "shira_xgb_linear_sums")
    return out_w, float(out_b[0])
