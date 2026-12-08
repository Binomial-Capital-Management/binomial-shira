from __future__ import annotations

import os
from typing import Any

import numpy as np
import shap as _shap
from shap import *

_REG = {"DecisionTreeRegressor", "ExtraTreeRegressor", "RandomForestRegressor", "ExtraTreesRegressor"}
last_backend = "shap"


def _threads() -> int:
    t = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(64, int(t)))


def _sk_name(model: Any) -> str | None:
    for k in type(model).__mro__:
        if k.__module__.startswith("sklearn.") and k.__name__ in _REG:
            return k.__name__
    return None


def _rows(model: Any, X: Any) -> np.ndarray | None:
    if type(X) is np.ndarray:
        a = X
    elif type(X).__name__ == "DataFrame" and type(X).__module__.startswith("pandas"):
        if not all(np.issubdtype(t, np.number) for t in X.dtypes):
            return None
        a = X.to_numpy(dtype=np.float64)
    else:
        return None
    if a.ndim != 2 or a.shape[0] < 1 or a.dtype.kind != "f" or a.shape[1] != getattr(model, "n_features_in_", -1):
        return None
    return np.ascontiguousarray(a, dtype=np.float64)


class TreeExplainer(_shap.TreeExplainer):
    __doc__ = _shap.TreeExplainer.__doc__

    def __init__(self, model: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(model, *args, **kwargs)
        self.__dict__["_shira_model"] = model

    def _shira_forest(self, model: Any) -> Any:
        key = (id(model), len(getattr(model, "estimators_", [model])))
        hit = self.__dict__.get("_shira_forest_cache")
        if hit is not None and hit[0] == key:
            return hit[1]
        from shira_cpp import outputs_cpp as _oc

        fr = _oc.from_sklearn(model, int(model.n_features_in_))
        self.__dict__["_shira_forest_cache"] = (key, fr)
        return fr

    def shap_values(self, X: Any, y: Any = None, tree_limit: int | None = None, approximate: bool = False,
                    check_additivity: bool = True, from_call: bool = False) -> Any:
        global last_backend
        model = self.__dict__.get("_shira_model")
        ok = (os.environ.get("SHIRA_SHAP_MODE", "fast") not in ("ordinary", "exact") and model is not None
              and _sk_name(model) is not None and getattr(model, "n_outputs_", 0) == 1
              and getattr(self, "data", None) is None and getattr(self, "feature_perturbation", "") == "tree_path_dependent"
              and getattr(self.model, "model_output", "") == "raw" and y is None and tree_limit in (None, -1)
              and not approximate)
        Xr = _rows(model, X) if ok else None
        if Xr is None:
            last_backend = "shap"
            return super().shap_values(X, y=y, tree_limit=tree_limit, approximate=approximate,
                                       check_additivity=check_additivity, from_call=from_call)
        out = self._shira_forest(model).shap(Xr, threads=_threads())
        nf = Xr.shape[1]
        assert out.shape == (Xr.shape[0], nf + 1), out.shape
        phi = np.ascontiguousarray(out[:, :nf])
        if check_additivity:
            self.assert_additivity(phi, np.asarray(model.predict(Xr), dtype=np.float64).reshape(-1))
        last_backend = "shira"
        return phi
