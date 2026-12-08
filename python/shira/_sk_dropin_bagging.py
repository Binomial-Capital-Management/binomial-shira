from __future__ import annotations

from typing import Any

import numpy as np

NAMES = ("BaggingRegressor", "BaggingClassifier")
ADA_REG = ("AdaBoostRegressor",)
ADA_CLF = ("AdaBoostClassifier",)
ADA = ADA_REG + ADA_CLF
ENSEMBLES = NAMES + ADA


def is_classifier(est: Any) -> bool:
    assert hasattr(est, "n_estimators")
    return type(est).__name__.endswith("Classifier")


def inner(est: Any) -> Any:
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    tree = getattr(est, "estimator", None)
    if tree is not None:
        return tree
    return DecisionTreeClassifier() if is_classifier(est) else DecisionTreeRegressor()


def estimator_why_not(est: Any) -> str | None:
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor

    tree = getattr(est, "estimator", None)
    assert hasattr(est, "n_estimators") and type(est).__name__ in ENSEMBLES
    if tree is None:
        return None
    clf = is_classifier(est)
    kinds = (DecisionTreeClassifier, ExtraTreeClassifier) if clf else (DecisionTreeRegressor, ExtraTreeRegressor)
    if isinstance(tree, kinds):
        return None
    return f"estimator {type(tree).__name__}: not a scikit-learn {'classification' if clf else 'regression'} tree"


def jobs(est: Any) -> int:
    import joblib

    if getattr(est, "n_jobs", None) is None:
        return 0
    try:
        out = int(joblib.effective_n_jobs(est.n_jobs))
    except ValueError:
        return 0
    assert out >= 1
    return min(out, 64)


def x32_args(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    if args:
        X, key = args[0], None
    else:
        X, key = kwargs.get("X"), "X"
    if not (isinstance(X, np.ndarray) and X.ndim == 2 and X.dtype.kind in "biuf" and X.size >= 1):
        return args, kwargs
    if X.dtype == np.float32 and X.flags.c_contiguous:
        return args, kwargs
    x32 = np.ascontiguousarray(X, dtype=np.float32)
    assert x32.shape == X.shape and x32.dtype == np.float32
    if key is None:
        return (x32,) + tuple(args[1:]), kwargs
    out = dict(kwargs)
    out["X"] = x32
    return args, out
