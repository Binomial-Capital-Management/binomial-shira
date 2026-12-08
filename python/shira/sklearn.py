from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import logging
from typing import Any

from . import _hgb_first_read as _hgb_fr
from . import _sk_first_read as _sk_fr
from . import _sk_dropin_glm as _glm
from . import _sk_dropin_kr as _kr
from . import _sk_dropin_gpr as _gpr
from . import _sk_dropin_liblinear as _liblin
from . import _sk_dropin_cluster as _clu
from . import _sk_dropin_svm as _svm
from . import _sk_dropin_hgb as _hgb
from . import _sk_dropin_linear as _lin
from . import _sk_dropin_more as _more
from . import _sk_dropin_trees as _trees
from . import _sk_dropin_bagging as _bag
from . import _sk_dropin_ada as _ada
from . import _sk_dropin_decomp as _dec

LOG = logging.getLogger("shira.sklearn")
last_backend: str | None = None
backend_history: list[str] = []

TREES = {"sklearn.tree": ("DecisionTreeRegressor", "DecisionTreeClassifier", "ExtraTreeRegressor",
                          "ExtraTreeClassifier"),
         "sklearn.ensemble": ("RandomForestRegressor", "RandomForestClassifier", "ExtraTreesRegressor",
                              "ExtraTreesClassifier", "IsolationForest", "BaggingRegressor",
                              "BaggingClassifier", "AdaBoostRegressor",
                              "AdaBoostClassifier")}
HGB = {"sklearn.ensemble": ("HistGradientBoostingRegressor", "HistGradientBoostingClassifier")}
GB = {"sklearn.ensemble": ("GradientBoostingRegressor", "GradientBoostingClassifier")}
ATTRS = {"sklearn.linear_model": {"LinearRegression": _lin.fit_linear_regression, "Ridge": _lin.fit_ridge,
                                  "LogisticRegression": _lin.fit_logistic, "Lasso": _more.fit_enet,
                                  "ElasticNet": _more.fit_enet, "BayesianRidge": _more.fit_bayes_ridge,
                                  "ARDRegression": _more.fit_ard, "Lars": _more.fit_lars,
                                  "LassoLars": _more.fit_lars},
         "sklearn.decomposition": {"PCA": _lin.fit_pca, "TruncatedSVD": _more.fit_truncated_svd,
                                   "FactorAnalysis": _more.fit_factor_analysis},
         "sklearn.naive_bayes": {"GaussianNB": _lin.fit_gaussian_nb},
         "sklearn.discriminant_analysis": {"LinearDiscriminantAnalysis": _more.fit_lda,
                                           "QuadraticDiscriminantAnalysis": _more.fit_qda}}
[ATTRS.setdefault(_m, {}).update(_t) for _m, _t in _glm.ROUTES.items()]
[ATTRS.setdefault(_m, {}).update(_t) for _m, _t in _kr.ROUTES.items()]
[ATTRS.setdefault(_m, {}).update(_t) for _m, _t in _gpr.ROUTES.items()]
[ATTRS.setdefault(_m, {}).update(_t) for _m, _t in _liblin.ROUTES.items()]
[ATTRS.setdefault(_m, {}).update(_t) for _m, _t in _clu.ROUTES.items()]
NOT_ROUTED: dict[str, tuple[str, ...]] = {}
_IN_STOCK: list[int] = []


def _method(base: Any, cls_name: str, mname: str, fn: Any, record: Any) -> Any:
    stock = getattr(base, mname)

    @functools.wraps(stock)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _IN_STOCK:
            return stock(self, *args, **kwargs)
        try:
            why, out = fn(self, *args, **kwargs)
        except (RuntimeError, AssertionError) as exc:
            why, out = f"engine: {exc}", None
        record("sklearn" if why else "shira", f"{cls_name}.{mname}", why)
        if why:
            _IN_STOCK.append(1)
            try:
                out = stock(self, *args, **kwargs)
            finally:
                _IN_STOCK.pop()
        return out

    return call


def _methods_family(routes: dict) -> dict:
    def build_of(name: str, fns: dict) -> Any:
        return lambda base, record: {m: _method(base, name, m, f, record) for m, f in fns.items()}
    return {mod: {n: build_of(n, fns) for n, fns in table.items()} for mod, table in routes.items()}


FAMILIES = (_svm.ROUTES, _methods_family(_dec.ROUTES))
WHY_NOT_ROUTED = "not routed to SHIRA yet"
_CLASSES: dict[str, tuple[str, Any, Any]] = {}


def _record(backend: str, name: str, reason: str | None = None) -> None:
    global last_backend
    assert backend in ("shira", "sklearn")
    if reason:
        LOG.warning("shira.sklearn: running stock %s: %s", name, reason)
    last_backend = backend
    backend_history.append(backend)


def _sparse(X: Any) -> bool:
    return hasattr(X, "tocsr") or hasattr(X, "tocsc")


def _fit_x(args: tuple, kwargs: dict) -> Any:
    assert isinstance(args, tuple) and isinstance(kwargs, dict)
    return args[0] if args else kwargs.get("X")


ISO_MIN_ROWS = 300_000


def _iso_stock_below(x_in: Any) -> int:
    from . import _machine

    shape = getattr(x_in, "shape", None)
    features = int(shape[1]) if shape is not None and len(shape) == 2 and int(shape[1]) >= 1 else 1
    out = int(_machine.value("iso_stock_below_rows", features))
    assert out >= 0
    return out


def _fit_trees(self: Any, base: Any, args: tuple, kwargs: dict, gb: bool = False) -> Any:
    name = base.__name__
    self.__dict__.pop("_shira_walk", None)
    if name == "IsolationForest" and _fit_iforest_one_call(self, args, kwargs):
        return self
    if name in _bag.ENSEMBLES:
        why = _bag.estimator_why_not(self)
        if why:
            base.fit(self, *args, **kwargs)
            _record("sklearn", name, why)
            return self
        args, kwargs = _bag.x32_args(args, kwargs)
    if name in _bag.ADA and _fit_ada_his_way(self, args, kwargs):
        return self

    def fit_any(est: Any, xs: Any, ys: Any, ws: Any = None) -> bool:
        from sklearn import config_context

        with config_context(skip_parameter_validation=True):
            _fit_trees_ordinary(est, base, (xs, ys) if ws is None else (xs, ys, ws), {}, gb)
        return last_backend == "shira"

    snap = _snapshot(self)
    try:
        if gb:
            ok = _sk_fr.gb_why_not(self, name, args, kwargs) is None and _sk_fr.gb_fit(
                self, *_sk_fr.fit_args(args, kwargs), fit_any, _env_cores())
        elif _sk_fr.why_not(self, name, args, kwargs) is not None:
            ok = False
        else:
            threads = _forest_threads(self, _default_cores(self)) if hasattr(self, "n_jobs") else _env_cores()
            ok = _sk_fr.fit(self, name, *_sk_fr.fit_args(args, kwargs), fit_any, threads)
    except FIRST_READ_ERRORS as e:
        _restore(self, snap)
        LOG.warning("shira.sklearn: %s: the first read did not apply (%s: %s); today's route", name, type(e).__name__, e)
        ok = False
    if not ok:
        return _fit_trees_ordinary(self, base, args, kwargs, gb)
    LOG.info("shira.sklearn: %s: %s", name, _sk_fr.log[-1]["line"])
    return self


FIRST_READ_ERRORS = (AssertionError, ValueError, RuntimeError, AttributeError, TypeError, ArithmeticError)


def _fit_iforest_one_call(self: Any, args: tuple, kwargs: dict) -> bool:
    from . import _sk_iforest as _if

    why = _if.why_not(self, args, kwargs)
    if why is not None:
        LOG.info("shira.sklearn: IsolationForest: the older route (%s)", why)
        return False
    self.__dict__.pop("_shira_fr_rows", None)
    snap = _snapshot(self)
    try:
        _if.fit(self, args, kwargs)
    except FIRST_READ_ERRORS as e:
        _restore(self, snap)
        self.__dict__.pop("_shira_if_samples", None)
        LOG.warning("shira.sklearn: IsolationForest: the one-call fit did not apply (%s: %s); the older route",
                    type(e).__name__, e)
        return False
    _record("shira", "IsolationForest")
    LOG.info("shira.sklearn: %s", _if.last_line[-1])
    return True


def _fit_ada_his_way(self: Any, args: tuple, kwargs: dict) -> bool:
    name = type(self).__name__
    assert name in _bag.ADA, name
    exact = _ada.exact_mode()
    kind = "exact" if exact else _ada.round_kind()
    if _ada.why_not(self, args, kwargs) is not None or (name in _bag.ADA_CLF and kind != "sample"):
        return False
    sw = args[2] if len(args) == 3 else kwargs.get("sample_weight")
    X, y, sw = _ada.prepare(self, args[0], args[1], sw)
    snap = _snapshot(self)
    th = _env_cores()
    rounds_all = kind == "all"
    try:
        with _trees.presort_threads(th), _trees.routed(), \
                _trees.default_mode(name, "ties" if rounds_all else None), \
                _trees.copies_mode(name in _bag.ADA_REG and not rounds_all), \
                (_trees.forest_session(min(64, th)) if rounds_all else contextlib.nullcontext()):
            _ada.fit(self, X, y, sw, min(64, th), exact=exact)
            shira, stock, why = _trees.counts()
    except FIRST_READ_ERRORS as e:
        _restore(self, snap)
        LOG.warning("shira.sklearn: %s: %s did not apply (%s: %s); stock's fit on SHIRA's builder", name,
                    "the exact chain" if exact else "the sampled round", type(e).__name__, e)
        return False
    _record("shira" if shira else "sklearn", name, why if stock else None)
    return True


def _snapshot(est: Any) -> tuple:
    import numpy as np

    rs = getattr(est, "random_state", None)
    kept = None
    if getattr(est, "warm_start", False):
        kept = {k: (list(v) if isinstance(v, list) else v) for k, v in est.__dict__.items()}
    snap = (np.random.get_state(), rs.get_state() if isinstance(rs, np.random.RandomState) else None, kept)
    assert len(snap) == 3
    return snap


def _restore(est: Any, snap: tuple) -> None:
    import numpy as np

    assert len(snap) == 3
    np.random.set_state(snap[0])
    if snap[1] is not None:
        est.random_state.set_state(snap[1])
    if snap[2] is not None:
        est.__dict__.clear()
        est.__dict__.update(snap[2])


def _fit_trees_ordinary(self: Any, base: Any, args: tuple, kwargs: dict, gb: bool = False) -> Any:
    self.__dict__.pop("_shira_fr_rows", None)
    self.__dict__.pop("_shira_if_samples", None)
    if _sparse(_fit_x(args, kwargs)):
        base.fit(self, *args, **kwargs)
        _record("sklearn", base.__name__, "sparse X")
        return self
    x_in = _fit_x(args, kwargs)
    rows = int(x_in.shape[0]) if hasattr(x_in, "shape") else (len(x_in) if x_in is not None else 0)
    iso_lo = _iso_stock_below(x_in) if base.__name__ == "IsolationForest" else 0
    if rows < iso_lo:
        base.fit(self, *args, **kwargs)
        _record("sklearn", base.__name__, f"IsolationForest with {rows} rows < {iso_lo} (switch iso_stock_below_rows)")
        return self
    cores = 1 if gb else _default_cores(self)
    single = not hasattr(self, "n_jobs")
    pre = _env_cores() if single else 1
    share = base.__name__ in _bag.ADA_CLF
    session = _trees.forest_session(min(64, pre)) if share else (
        contextlib.nullcontext() if single else _trees.forest_session(_forest_threads(self, cores)))
    tie = ("exact" if _ada.exact_mode() else "ties") if share else None
    with _trees.presort_threads(pre), _trees.routed(), _trees.default_mode(base.__name__, tie), \
            _trees.copies_mode(base.__name__ in _bag.ADA_REG), \
            (_trees.gb_session() if gb else contextlib.nullcontext()), session:
        jobs = _bag.jobs(self) if base.__name__ in _bag.NAMES else 0
        if cores > 1 or jobs > 1:
            import joblib

            with joblib.parallel_backend("threading", n_jobs=max(cores, jobs)):
                base.fit(self, *args, **kwargs)
        else:
            base.fit(self, *args, **kwargs)
        shira, stock, why = _trees.counts()
    _record("shira" if shira else "sklearn", base.__name__, why if stock else None)
    return self


def _forest_threads(est: Any, cores: int) -> int:
    assert cores >= 1 and hasattr(est, "n_jobs")
    if cores > 1:
        return min(cores, 64)
    import joblib

    trees = max(1, int(getattr(est, "n_estimators", 1)))
    try:
        jobs = int(joblib.effective_n_jobs(est.n_jobs))
    except ValueError:
        jobs = 1
    return max(1, min(jobs, trees, 64))


def _default_cores(est: Any) -> int:
    if getattr(est, "n_jobs", 0) is not None or not hasattr(est, "estimators_") and not hasattr(est, "n_estimators"):
        return 1
    return max(1, min(_env_cores(), int(getattr(est, "n_estimators", 1))))


def _env_cores() -> int:
    from . import _threads

    return _threads.env_budget()


def _fit_hgb(self: Any, base: Any, X: Any, y: Any, sample_weight: Any, kwargs: dict) -> Any:
    classifier = base.__name__.endswith("Classifier")
    extra = {k: v for k, v in kwargs.items() if v is not None}

    def stock_fit(est: Any, x: Any, yy: Any, sw: Any) -> Any:
        return base.fit(est, x, yy, sample_weight=sw)

    def ordinary(est: Any, sf: Any, x: Any, yy: Any, sw: Any, cl: bool) -> str | None:
        return _hgb.x86_guard(x) or _hgb.fit_on_shira(est, sf, x, yy, sw, cl)

    frame = _hgb_fr.numeric_frame(self, X)
    if frame is None or _hgb.why_not(self, frame, y, extra) is not None:
        frame = None
    Xr = X if frame is None else frame
    why, line, used = _hgb.why_not(self, Xr, y, extra), "", False
    snap = _snapshot(self)
    try:
        if why and _hgb_fr.why_stock_grown(self, Xr, y, why, classifier, extra) is None:
            used, (why, line) = True, _hgb_fr.fit_stock_grown(self, base.fit, Xr, y, sample_weight, classifier, extra)
        elif not why and _hgb_fr.why_not(self, Xr, classifier) is None:
            used, (why, line) = True, _hgb_fr.fit(self, stock_fit, Xr, y, sample_weight, classifier, ordinary)
    except FIRST_READ_ERRORS as e:
        _restore(self, snap)
        LOG.warning("shira.sklearn: %s: the first read did not apply (%s: %s); today's route", base.__name__,
                    type(e).__name__, e)
        used, line = False, ""
    if not why and not used:
        why = ordinary(self, stock_fit, Xr, y, sample_weight, classifier)
    if line:
        LOG.info("shira.sklearn: %s: %s", base.__name__, line)
    if why:
        self.__dict__.pop("_shira_fr_rows", None)
        base.fit(self, X, y, sample_weight=sample_weight, **kwargs)
    elif frame is not None:
        _hgb_fr.set_frame_names(self, X)
    _record("sklearn" if why else "shira", base.__name__, why)
    return self


def _float32(X: Any) -> bool:
    import numpy as np

    dt = getattr(X, "dtype", None)
    if isinstance(dt, np.dtype):
        return dt == np.float32
    dts = getattr(X, "dtypes", None)
    try:
        return dts is not None and len(dts) > 0 and all(np.dtype(d) == np.float32 for d in dts)
    except TypeError:
        return False


_F32_SHIRA = frozenset({"PoissonRegressor", "GammaRegressor", "TweedieRegressor", "HuberRegressor", "QuantileRegressor",
                        "SGDRegressor", "KernelRidge"})
_F32_OWN_FIT = frozenset({"LinearSVC", "LinearSVR",
                          "KMeans", "AgglomerativeClustering"})


def _f32_on_shira(name: str) -> bool:
    from ._sk_dropin_glm import _exact

    if name in _F32_OWN_FIT:
        return True
    return name in _F32_SHIRA and not _exact()


def _f32_cast(self: Any, name: str, args: tuple, kwargs: dict) -> None:
    import numpy as np

    y = args[1] if len(args) > 1 else kwargs.get("y")
    y32 = getattr(y, "dtype", None) == np.float32
    if name == "SGDRegressor":
        self.coef_ = np.asarray(self.coef_, dtype=np.float32)
    elif name == "KernelRidge":
        if y32:
            self.dual_coef_ = np.asarray(self.dual_coef_, dtype=np.float32)
        if self.X_fit_.dtype != np.float32:
            self.X_fit_ = np.asarray(self.X_fit_, dtype=np.float32)
    elif name in ("PoissonRegressor", "GammaRegressor", "TweedieRegressor") and y32 and self.solver == "newton-cholesky":
        self.coef_ = np.asarray(self.coef_, dtype=np.float32)
        self.intercept_ = np.float32(self.intercept_)


_ARGS: dict[Any, tuple[int, frozenset, bool]] = {}


def _args_fit(fn: Any, n_pos: int, kwargs: dict) -> bool:
    if fn not in _ARGS:
        import inspect

        ps = list(inspect.signature(fn).parameters.values())[1:]
        pos = sum(1 for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))
        names = frozenset(p.name for p in ps if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
        _ARGS[fn] = (pos, names, any(p.kind == p.VAR_KEYWORD for p in ps))
    pos, names, var_kw = _ARGS[fn]
    return n_pos <= pos and (var_kw or all(k in names for k in kwargs))


def _fit_attrs(self: Any, base: Any, fn: Any, args: tuple, kwargs: dict) -> Any:
    from ._sk_dropin_linear import PreEngineInputError

    f32 = _float32(_fit_x(args, kwargs))
    if not _args_fit(fn, len(args), kwargs):
        why = "SHIRA's input check raised TypeError; stock re-run"
    elif f32 and not _f32_on_shira(base.__name__):
        why = "float32 input (dtype and float32 rounding follow stock)"
    else:
        try:
            why = fn(self, *args, **kwargs)
        except PreEngineInputError as exc:
            why = f"SHIRA's input check raised {exc.kind}; stock re-run"
        except (RuntimeError, AssertionError) as exc:
            why = f"engine: {exc}"
    if why and not getattr(why, "done", False):
        _stock_fit_validated(self, base, args, kwargs)
    elif not why and f32:
        _f32_cast(self, base.__name__, args, kwargs)
    _record("sklearn" if why else "shira", base.__name__, why)
    return self


@functools.cache
def _fit_skips_nested(base: Any) -> bool:
    f = base.fit
    if not hasattr(f, "__wrapped__"):
        return False
    return inspect.getclosurevars(f).nonlocals.get("prefer_skip_nested_validation") is True


def _stock_fit_validated(self: Any, base: Any, args: tuple, kwargs: dict) -> None:
    from sklearn import config_context, get_config

    if get_config().get("skip_parameter_validation", False) or not _fit_skips_nested(base):
        base.fit(self, *args, **kwargs)
        return
    with config_context(skip_parameter_validation=True):
        base.fit(self, *args, **kwargs)


def _validate_params_like_stock(est: Any) -> None:
    from sklearn import get_config

    if not get_config().get("skip_parameter_validation", False) and hasattr(est, "_validate_params"):
        est._validate_params()


def _estimators_samples(self: Any) -> list:
    import numpy as np

    own = self.__dict__.get("_shira_if_samples")
    if own is not None:
        return [np.array(r, dtype=np.int64) for r in own]
    samples = self._shira_base.estimators_samples_.fget(self)
    rows = self.__dict__.get("_shira_fr_rows")
    if rows is None:
        return samples
    assert all(int(s.max(initial=-1)) < rows.size for s in samples)
    out = [np.asarray(rows, dtype=np.int64)[s] for s in samples]
    assert len(out) == len(samples)
    return out


def _make(module: str, name: str, kind: str, fn: Any = None) -> Any:
    base = getattr(importlib.import_module(module), name)

    @functools.wraps(base.fit)
    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kind != "stock":
            _validate_params_like_stock(self)
        self.__dict__.pop("_shira_walk", None)
        if kind in ("trees", "gb"):
            return _fit_trees(self, base, args, kwargs, gb=kind == "gb")
        if kind == "hgb" and 2 <= len(args) <= 3:
            sw = args[2] if len(args) == 3 else kwargs.pop("sample_weight", None)
            return _fit_hgb(self, base, args[0], args[1], sw, kwargs)
        if kind == "attrs":
            return _fit_attrs(self, base, fn, args, kwargs)
        base.fit(self, *args, **kwargs)
        _record("sklearn", name, WHY_NOT_ROUTED if kind == "stock" else "X and y must be positional")
        return self

    extra = {"estimators_samples_": property(_estimators_samples, doc=_estimators_samples.__doc__)} \
        if kind == "trees" and isinstance(getattr(base, "estimators_samples_", None), property) else {}
    if kind in ("trees", "gb", "hgb"):
        from . import _sk_walk

        if name in _sk_walk.HGB:
            extra = {**extra, **_sk_walk.make_hgb(base, _record)}
        if name in _sk_walk.WALK:
            extra = {**extra, **_sk_walk.make(base, _record)}
        elif name in _sk_walk.GB:
            extra = {**extra, **_sk_walk.make_gb(base, _record)}
    if kind != "stock":
        from . import _sk_linpredict

        extra = {**_sk_linpredict.methods(base, _record), **extra}
    cls = type(name, (base,), {"fit": fit, "__module__": __name__, "__doc__": base.__doc__,
                                "_shira_base": base, "_shira_kind": kind, **extra})
    _CLASSES[name] = (module, base, cls)
    return cls


def _make_family(module: str, name: str, build: Any) -> Any:
    base = getattr(importlib.import_module(module), name)
    ns = {"__module__": __name__, "__doc__": base.__doc__, "_shira_base": base, "_shira_kind": "family"}
    from . import _sk_linpredict

    ns.update(_sk_linpredict.methods(base, _record))
    ns.update(build(base, _record))
    assert "fit" in ns, f"{name}: a family must replace fit"
    cls = type(name, (base,), ns)
    _CLASSES[name] = (module, base, cls)
    return cls


def _build() -> None:
    for module, names in TREES.items():
        for n in names:
            globals()[n] = _make(module, n, "trees")
    for module, names in HGB.items():
        for n in names:
            globals()[n] = _make(module, n, "hgb")
    for module, names in GB.items():
        for n in names:
            globals()[n] = _make(module, n, "gb")
    for module, table in ATTRS.items():
        for n, fn in table.items():
            globals()[n] = _make(module, n, "attrs", fn)
    for module, names in NOT_ROUTED.items():
        for n in names:
            globals()[n] = _make(module, n, "stock")
    for routes in FAMILIES:
        for module, table in routes.items():
            for n, build in table.items():
                globals()[n] = _make_family(module, n, build)
    assert len(_CLASSES) >= 25


_build()
[setattr(globals()[_c], _n, _f) for _c, _t in _kr.METHODS.items() for _n, _f in _t.items()]
[setattr(globals()[_c], _n, _f) for _c, _t in _gpr.METHODS.items() for _n, _f in _t.items()]
importlib.import_module("._sk_dropin_prep", __package__).install(globals(), _CLASSES, _record)
importlib.import_module("shira._sk_dropin_neighbors").install(globals(), _CLASSES, _record)


def _mlp_fit_recorder(ours: Any, name: str) -> Any:
    def _fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = ours._fit(self, *args, **kwargs)
        _record("shira", f"{name}.fit")
        return out
    return _fit


def _make_mlp() -> None:
    from . import _sk_dropin_mlp as _mlp

    mod = importlib.import_module("sklearn.neural_network")
    for name in ("MLPRegressor", "MLPClassifier"):
        base, ours = getattr(mod, name), getattr(_mlp, name)
        cls = type(name, (ours,), {"_fit": _mlp_fit_recorder(ours, name), "__module__": __name__,
                                   "__doc__": base.__doc__, "_shira_base": base, "_shira_kind": "mlp"})
        _CLASSES[name] = ("sklearn.neural_network", base, cls)
        globals()[name] = cls


_make_mlp()


def _make_rbm() -> None:
    from . import _sk_dropin_rbm as _rbm

    base = importlib.import_module("sklearn.neural_network").BernoulliRBM
    ours = _rbm.BernoulliRBM

    def fit(self: Any, X: Any, y: Any = None) -> Any:
        out = ours.fit(self, X, y)
        _record("shira", "BernoulliRBM.fit")
        return out

    def partial_fit(self: Any, X: Any, y: Any = None) -> Any:
        out = ours.partial_fit(self, X, y)
        _record("shira", "BernoulliRBM.partial_fit")
        return out

    cls = type("BernoulliRBM", (ours,), {"fit": fit, "partial_fit": partial_fit, "__module__": __name__,
                                         "__doc__": base.__doc__, "_shira_base": base, "_shira_kind": "rbm"})
    _CLASSES["BernoulliRBM"] = ("sklearn.neural_network", base, cls)
    globals()["BernoulliRBM"] = cls


_make_rbm()


from . import _sk_dropin_cv as _cv

cross_val_score = _cv.cross_val_score
cross_validate = _cv.cross_validate


_PATCHED: dict[tuple[str, str], Any] = {}
_CV_NAMES = ("cross_val_score", "cross_validate")


def patch() -> None:
    for name, (module, base, cls) in _CLASSES.items():
        mod = importlib.import_module(module)
        _PATCHED.setdefault((module, name), base)
        setattr(mod, name, cls)
    ms = importlib.import_module("sklearn.model_selection")
    for n in _CV_NAMES:
        _PATCHED.setdefault(("sklearn.model_selection", n), _cv.STOCK[n])
        setattr(ms, n, getattr(_cv, n))
    assert _PATCHED


def unpatch() -> None:
    for (module, name), stock in _PATCHED.items():
        setattr(importlib.import_module(module), name, stock)
    _PATCHED.clear()


def supported() -> dict[str, str]:
    return {n: ("stock" if cls._shira_kind == "stock" else "shira") for n, (_, _, cls) in _CLASSES.items()}


def stock_class(est_or_cls: Any) -> Any:
    cls = est_or_cls if isinstance(est_or_cls, type) else type(est_or_cls)
    return getattr(cls, "_shira_base", cls)


__all__ = sorted(_CLASSES) + ["cross_val_score", "cross_validate", "patch", "unpatch", "supported",
                              "stock_class", "last_backend", "backend_history"]
