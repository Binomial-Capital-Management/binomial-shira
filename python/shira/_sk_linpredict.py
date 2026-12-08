from __future__ import annotations

import ctypes
import os
from typing import Any

import numpy as np

from . import _lib as _shlib

_PROBA: list = []


def _proba_fn() -> Any:
    if not _PROBA:
        f = _shlib.lib().shira_lin_proba
        f.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
                      ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
        f.restype = ctypes.c_int64
        _PROBA.append(f)
    return _PROBA[0]


def _threads() -> int:
    t = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(64, int(t)))


OWNERS = {"_decision_function": "LinearModel", "decision_function": "LinearClassifierMixin",
          "_linear_predictor": "_GeneralizedLinearRegressor"}


def _owner(cls: type, name: str) -> str | None:
    for k in cls.__mro__:
        if name in k.__dict__:
            return k.__name__
    return None


def _proba_pack(est: Any) -> tuple | None:
    d = est.__dict__
    c, b, cl = d.get("coef_"), d.get("intercept_"), d.get("classes_")
    if type(c) is not np.ndarray or c.dtype != np.float64 or c.ndim != 2 or cl is None or b is None:
        return None
    key = (id(c), id(b), id(cl), c.shape)
    hit = d.get("_shira_lin_pack")
    if hit is not None and hit[0] == key:
        return hit[1]
    K = int(np.asarray(cl).size)
    pk = None
    if K >= 2 and c.shape[0] == (1 if K == 2 else K) and bool(np.isfinite(c).all()):
        W = np.ascontiguousarray(c)
        bb = np.ascontiguousarray(np.broadcast_to(np.asarray(b, dtype=np.float64), (W.shape[0],)))
        pk = (W, bb, K)
    d["_shira_lin_pack"] = (key, pk)
    return pk


def _plain(est: Any, X: Any) -> bool:
    d = est.__dict__
    if type(X) is not np.ndarray or X.ndim != 2 or X.dtype not in (np.float32, np.float64) or not X.flags.c_contiguous \
            or X.shape[0] < 1 or "feature_names_in_" in d or X.shape[1] != d.get("n_features_in_", -1):
        return False
    coef = d.get("coef_")
    return type(coef) is np.ndarray and coef.dtype == np.float64 and coef.ndim in (1, 2) and \
        coef.shape[-1] == X.shape[1] and bool(np.isfinite(coef).all())


def _rows_ok(out: np.ndarray, X: np.ndarray) -> bool:
    if np.isfinite(np.add.reduce(out, axis=None)):
        return True
    fin = np.isfinite(out)
    if bool(fin.all()):
        return True
    bad = np.flatnonzero(~fin.reshape(fin.shape[0], -1).all(axis=1))
    return bool(np.isfinite(X[bad]).all())


def methods(base: type, record: Any) -> dict:
    name = base.__name__
    ns: dict = {}
    if _owner(base, "_decision_function") == OWNERS["_decision_function"]:
        def _decision_function(self: Any, X: Any) -> Any:
            if _plain(self, X):
                c = self.coef_
                out = X @ c if c.ndim == 1 else X @ c.T
                out += self.intercept_
                if _rows_ok(out, X):
                    record("shira", name)
                    return out
            record("sklearn", name, "_decision_function: not a plain finite float ndarray of the fitted width (stock's method)")
            return base._decision_function(self, X)

        ns["_decision_function"] = _decision_function
    if _owner(base, "decision_function") == OWNERS["decision_function"]:
        def decision_function(self: Any, X: Any) -> Any:
            if _plain(self, X):
                c = self.coef_
                scores = X @ (c.T if c.ndim == 2 else c)
                scores += self.intercept_
                if _rows_ok(scores, X):
                    record("shira", name)
                    return scores.reshape((-1,)) if (scores.ndim > 1 and scores.shape[1] == 1) else scores
            record("sklearn", name, "decision_function: not a plain finite float ndarray of the fitted width (stock's method)")
            return base.decision_function(self, X)

        decision_function.__doc__ = base.decision_function.__doc__
        ns["decision_function"] = decision_function
    if _owner(base, "_linear_predictor") == OWNERS["_linear_predictor"]:
        def _linear_predictor(self: Any, X: Any) -> Any:
            if _plain(self, X):
                out = X @ self.coef_
                out += self.intercept_
                if _rows_ok(out, X):
                    record("shira", name)
                    return out
            record("sklearn", name, "_linear_predictor: not a plain finite float ndarray of the fitted width (stock's method)")
            return base._linear_predictor(self, X)

        ns["_linear_predictor"] = _linear_predictor
    if _owner(base, "predict_proba") == "LogisticRegression":
        def predict_proba(self: Any, X: Any) -> Any:
            pk = _proba_pack(self)
            if pk is not None and type(X) is np.ndarray and X.ndim == 2 and X.flags.c_contiguous and \
                    X.dtype in (np.float32, np.float64) and X.shape[0] >= 1 and X.shape[1] == pk[0].shape[1] and \
                    "feature_names_in_" not in self.__dict__:
                W, bb, K = pk
                out = np.empty((X.shape[0], K))
                nbad = _proba_fn()(X.ctypes.data, int(X.dtype == np.float64), X.shape[0], X.shape[1], W.ctypes.data, K,
                                   bb.ctypes.data, _threads(), out.ctypes.data)
                if nbad == 0:
                    record("shira", name)
                    return out
            record("sklearn", name, "predict_proba: not the plain case, or a decision value overflowed (stock's method)")
            return base.predict_proba(self, X)

        predict_proba.__doc__ = base.predict_proba.__doc__
        ns["predict_proba"] = predict_proba
    return ns
