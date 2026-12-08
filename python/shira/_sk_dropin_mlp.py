from __future__ import annotations

import ctypes
import numbers
import os
import threading
import warnings
import weakref
from itertools import pairwise

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier as _StockMLPClassifier
from sklearn.neural_network import MLPRegressor as _StockMLPRegressor
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer, SGDOptimizer
from sklearn import get_config
from sklearn.base import _fit_context
from sklearn.preprocessing import LabelBinarizer
from sklearn.utils import check_random_state
from sklearn.utils._available_if import available_if
from sklearn.utils.multiclass import _check_partial_fit_first_call, type_of_target
from sklearn.utils.validation import validate_data

ACT = {"identity": 0, "logistic": 1, "tanh": 2, "relu": 3}
EXP_OUT = 256
POISSON_LOSS = 512
LOGISTIC_OUT, SOFTMAX_OUT, LOG_LOSS, ONE_CLASS = 1024, 2048, 4096, 8192
SW32, BM64 = 16384, 32768


def _out_bits(est) -> int:
    return {"exp": EXP_OUT, "logistic": LOGISTIC_OUT, "softmax": SOFTMAX_OUT}.get(est.out_activation_, 0)


def _act_code(activation, exp_out, poisson=None) -> int:
    poisson = exp_out if poisson is None else poisson
    return ACT[activation] | (EXP_OUT if exp_out else 0) | (POISSON_LOSS if poisson else 0)


def _exp_out(est, first_pass) -> bool:
    return est.loss == "poisson" if first_pass else est.out_activation_ == "exp"
_DONE: list = []


def _l():
    from ._lib import lib
    h = lib()
    if not _DONE:
        P, I64, I32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
        h.shira_mlp_fit.argtypes = [P, I32, P, I64, I32, P, I32, I32, I32, P, I32, I32, I64, I32, P, P, I32, P, P, P, P,
                                    P, P, P, I32, I32, ctypes.c_double, P, P, P, P, P]
        h.shira_mlp_adam_lr.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, I64]
        h.shira_mlp_adam_lr.restype = ctypes.c_double
        h.shira_mlp_predict.argtypes = [P, I64, I32, P, I32, P, I32, P, I32]
        h.shira_mlp_predict32.argtypes = [P, I64, I32, P, I32, P, I32, P, I32]
        h.shira_nn_park_calls.argtypes = []
        h.shira_nn_park_calls.restype = ctypes.c_int64
        h.shira_mt_draws.argtypes = [P, P, ctypes.c_double, ctypes.c_double, I64, P, I64, P]
        h.shira_mlp_fit_sparse.argtypes = [P, P, P, I32, I64, I64, P, I32, P, I32, I32, I32, P, I32, I32, I64, I32,
                                           P, P, I32, P, P, P, P, P, P, P, I32, I32, ctypes.c_double, P, P, P, P, P]
        h.shira_mlp_fit_sparse.restype = ctypes.c_int
        h.shira_mlp_predict_sparse.argtypes = [P, P, P, I32, I64, I64, I32, P, I32, P, I32, P]
        h.shira_mlp_predict_sparse.restype = ctypes.c_int
        h.shira_mlp_fit_lbfgs.argtypes = [P, P, I64, I32, P, I32, P, P, I32, P, P, P, P, I32, P, P, P, I64, I32]
        h.shira_mlp_fit_lbfgs.restype = ctypes.c_int
        h.shira_mlp_fit_lbfgs_sparse.argtypes = [P, P, P, I32, I64, I64, P, I32, P, I32, P, P, I32, P, P, P, P, I32, P,
                                                 P, P, I64, I32]
        h.shira_mlp_fit_lbfgs_sparse.restype = ctypes.c_int
        h.shira_mlp_fit_lbfgs_f32.argtypes = [P, P, I64, I32, P, I32, P, P, I32, P, P, P, P, I32, P, P, P, I64, I32]
        h.shira_mlp_fit_lbfgs_f32.restype = ctypes.c_int
        h.shira_mlp_fit_lbfgs_r32.argtypes = [P, P, I64, I32, P, I32, P, P, I32, P, P, P, P, I32, P, P, P, I64, I32]
        h.shira_mlp_fit_lbfgs_r32.restype = ctypes.c_int
        h.shira_mlp_fit_many.argtypes = [I32, P, I32, P, I64, I32, P, I32, I32, I32, P, I32, I32, P, P, P, I32, P, P,
                                         I32, P, P, P, P, P, P, P, I32, P, P]
        h.shira_mlp_pf.argtypes = [P, I32, P, I64, I32, P, I32, I32, I32, P, I32, I64, I32, P, I64, I32, P, I32, P, P,
                                   P, P, P, P, P, P, P, I32, P, P, P]
        h.shira_nn_label_map.argtypes = [P, I64, P, I32, I32, P]
        h.shira_nn_label_map.restype = ctypes.c_int64
        h.shira_nn_argmax_rows.argtypes = [P, I64, I64, P, I32]
        h.shira_mlp_pf2.argtypes = [P, P, P, P, P]
        h.shira_mlp_pf2.restype = ctypes.c_int
        h.shira_nn_all_finite.argtypes = [P, I64, I32]
        h.shira_nn_all_finite.restype = ctypes.c_int
        for f in ("shira_mlp_fit", "shira_mlp_predict", "shira_mt_draws", "shira_mlp_fit_many",
                  "shira_mlp_predict32", "shira_mlp_pf", "shira_nn_argmax_rows"):
            getattr(h, f).restype = ctypes.c_int
        _DONE.append(True)
    return h


def _park() -> int:
    return 1 if threading.active_count() == 1 else 0


def _threads() -> int:
    from ._threads import affinity_cores
    cap = os.environ.get("SHIRA_THREADS", "").strip()
    return int(cap) if cap.isdigit() and int(cap) > 0 else affinity_cores()


PREDICT32_MIN_WIDTH = 256


def _predict32(est) -> bool:
    env = os.environ.get("SHIRA_MLP_PREDICT32", "")
    if env == "1":
        return True
    if env == "0" or os.environ.get("SHIRA_MLP_EXACT", "") == "1":
        return False
    return max((c.shape[1] for c in est.coefs_[:-1]), default=0) >= PREDICT32_MIN_WIDTH


def _poisson_exact() -> bool:
    return os.environ.get("SHIRA_MLP_POISSON_FAST", "") == "0"


def _not_covered(est) -> str | None:
    if est.solver not in ("adam", "sgd", "lbfgs"):
        return f"solver={est.solver!r}"
    if getattr(est, "loss", "squared_error") not in est._SHIRA_LOSSES:
        return f"loss={est.loss!r}"
    if est.activation not in ACT:
        return f"activation={est.activation!r}"
    return None


def _flat(arrs: list) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate([a.ravel() for a in arrs]), dtype=np.float64)


def _csr(X):
    X = X.tocsr() if X.format != "csr" else X
    ip = np.ascontiguousarray(X.indptr, dtype=np.int64)
    ix = np.ascontiguousarray(X.indices, dtype=np.int32)
    dt = np.ascontiguousarray(X.data)
    return ip, ix, dt, X.shape[1]


def _lbfgs_arch_check(est, units: list, n_out: int) -> None:
    old = [est.coefs_[0].shape[0]] + [c.shape[1] for c in est.coefs_]
    if old == list(units):
        return
    est.n_outputs_ = n_out
    n_old = len(old) - 1
    if n_old + 1 > len(units):
        raise IndexError("list index out of range")
    p_old = sum(a * b + b for a, b in pairwise(old))
    start = 0
    for i in range(n_old):
        fi, fo = units[i], units[i + 1]
        size = max(0, min(start + fi * fo, p_old) - min(start, p_old))
        if size != fi * fo:
            raise ValueError(f"cannot reshape array of size {size} into shape ({fi},{fo})")
        start += fi * fo
    raise ValueError("lbfgs warm_start with a different layer width or output count: stock scikit-learn reads past "
                     "its gradient here and its result is undefined; refit without warm_start")


def _split(flat: np.ndarray, units: list, dtype) -> tuple[list, list]:
    coefs, inters, off = [], [], 0
    for fi, fo in pairwise(units):
        coefs.append(flat[off:off + fi * fo].reshape(fi, fo).astype(dtype, copy=True))
        off += fi * fo
    for fo in units[1:]:
        inters.append(flat[off:off + fo].astype(dtype, copy=True))
        off += fo
    return coefs, inters


class _PFScratch:
    __slots__ = ("L", "ib", "db", "ptrs", "ibp", "dbp", "pp", "w_objs", "mo_objs", "params")

    def __init__(self, L: int):
        assert L >= 1
        self.L = L
        self.ib = np.zeros(16 + (L + 1) + 4 * L + 6, dtype=np.int64)
        self.db = np.zeros(24)
        self.ptrs = np.zeros(1 + 10 * L, dtype=np.uintp)
        self.ibp, self.dbp, self.pp = self.ib.ctypes.data, self.db.ctypes.data, self.ptrs.ctypes.data
        self.w_objs, self.mo_objs, self.params = None, None, None


_PF_SCRATCH: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_MISSING = object()


def _same_objs(a, b) -> bool:
    return b is not None and len(a) == len(b) and all(x is y for x, y in zip(a, b))


class _MLPBase:

    def _fit(self, X, y, sample_weight=None, incremental=False):
        if incremental and self._shira_pf_fast(X, y, sample_weight):
            return self
        hidden = self.hidden_layer_sizes
        hidden = list(hidden) if hasattr(hidden, "__iter__") else [hidden]
        if np.any(np.array(hidden) <= 0):
            raise ValueError(f"hidden_layer_sizes must be > 0, got {hidden}.")
        first_pass = not hasattr(self, "coefs_") or (not self.warm_start and not incremental)
        why = _not_covered(self)
        if why:
            raise NotImplementedError(f"shira {type(self).__name__}: {why} is not covered yet")
        X, y = self._validate_input(X, y, incremental, reset=first_pass)
        sw, sw32 = None, False
        if sample_weight is not None:
            from sklearn.utils.validation import _check_sample_weight
            checked = _check_sample_weight(sample_weight, X)
            sw32 = checked.dtype == np.float32
            sw = np.ascontiguousarray(checked, dtype=np.float64)
        y = y.reshape((-1, 1)) if y.ndim == 1 else y
        units = [X.shape[1]] + [int(h) for h in hidden] + [y.shape[1]]
        if self.early_stopping and incremental and self.solver != "lbfgs":
            raise ValueError("partial_fit does not support early_stopping=True")
        n_out = y.shape[1]
        if self.solver == "lbfgs":
            self._fit_lbfgs_cpp(X, y, units, sw, first_pass, n_out, sw32)
            return self
        if not first_pass:
            units, y = self._continuation_checks(X, y, units)
            if not all(a.flags.writeable for a in self.coefs_ + self.intercepts_):
                raise ValueError("output array is read-only")
            if X.dtype == np.float32 and self.coefs_[0].dtype == np.float64:
                X = X.astype(np.float64)
        self._random_state = check_random_state(self.random_state)
        self._run(X if hasattr(X, "toarray") else np.ascontiguousarray(X), np.ascontiguousarray(y, dtype=np.float64),
                  units, sw,
                  None if first_pass else self._cont_state(incremental), incremental, n_out, sw32)
        return self

    def _shira_pf_fast(self, X, y, sample_weight) -> bool:
        opt = getattr(self, "_optimizer", None)
        if (sample_weight is not None or self.verbose or self.early_stopping or self.solver == "lbfgs"
                or not hasattr(self, "coefs_") or hasattr(X, "toarray") or type(opt) not in (AdamOptimizer, SGDOptimizer)
                or _not_covered(self)):
            return False
        hidden = self.hidden_layer_sizes
        hid = list(hidden) if hasattr(hidden, "__iter__") else [hidden]
        w = self.coefs_ + self.intercepts_
        L = len(self.coefs_)
        if len(hid) != L - 1 or not all(isinstance(h, numbers.Integral) and h > 0 for h in hid):
            return False
        rs, seed = self._shira_rng()
        if rs is None:
            return False
        lean = self._shira_lean_xy(X, y)
        Xv, Yv = lean if lean is not None else self._validate_input(X, y, True, False)
        Yv = Yv.reshape(-1, 1) if Yv.ndim == 1 else Yv
        old = [self.coefs_[0].shape[0]] + [c.shape[1] for c in self.coefs_]
        if hasattr(Xv, "toarray") or Xv.ndim != 2:
            return False
        units = [Xv.shape[1]] + [int(h) for h in hid] + [Yv.shape[1]]
        old2, yk = self._continuation_checks(Xv, Yv, units)
        dt = Xv.dtype
        if (old2 != old or yk is not Yv or Xv.shape[1] != old[0] or Yv.shape[1] != old[-1]
                or any(a.dtype != dt or not a.flags.c_contiguous or not a.flags.writeable for a in w)):
            return False
        adam = type(opt) is AdamOptimizer
        ms, vs = (opt.ms, opt.vs) if adam else (opt.velocities, None)
        kept = ms + (vs or [])
        if len(ms) != 2 * L or any(a.shape != b.shape or a.dtype not in (np.float32, np.float64) or
                                   not a.flags.c_contiguous for a, b in zip(kept, w + (w if adam else []))):
            return False
        f32 = dt == np.float32
        act = self._shira_act(False)
        exact = not f32 and (os.environ.get("SHIRA_MLP_EXACT", "") == "1" or self._shira_exact_default(act))
        engine, mode = (2, 0) if exact else (0, 1 if f32 else 0)
        bm64 = bool(f32 and ms[-1].dtype == np.float64)
        odt = [dt] * L + [np.float64 if bm64 else dt] * L
        mso = [np.empty(a.shape, dtype=d) for a, d in zip(w, odt)]
        vso = [np.empty(a.shape, dtype=d) for a, d in zip(w, odt)] if adam else None
        n = Xv.shape[0]
        if self.batch_size == "auto":
            batch = min(200, n)
        else:
            if self.batch_size > n:
                warnings.warn("Got `batch_size` less than 1 or larger than sample size. It is going to be clipped")
            batch = int(np.clip(self.batch_size, 1, n))
        if not all(isinstance(v, numbers.Real) for v in (self.alpha, self.tol, self.n_iter_no_change)):
            self._shira_param_errors()
            return False
        sc = self._pf_scratch(L)
        ib, db, pt = sc.ib, sc.db, sc.ptrs
        ib[:14] = (int(f32), n, L, act | (BM64 if bm64 else 0), engine, mode, int(self.n_iter_no_change), batch,
                   int(bool(self.shuffle)), seed, _threads(), int(f32), _park(), 3 if adam else 4)
        d0, o0 = 17 + L, 17 + 3 * L
        ib[16:d0] = old
        ib[d0:o0] = [a.dtype == np.float32 for a in ms]
        ib[o0:o0 + 2 * L] = [d == np.float32 for d in odt]
        best0 = np.inf if self.best_loss_ is None else float(self.best_loss_)
        bval = -np.inf if self.best_validation_score_ is None else float(self.best_validation_score_)
        if adam:
            db[:6] = (self.alpha, opt.learning_rate_init, opt.beta_1, opt.beta_2, opt.epsilon, self.tol)
        else:
            db[:6] = (self.alpha, opt.learning_rate_init, 0.9, 0.999, 1e-8, self.tol)
            db[17:22] = (opt.momentum, float(bool(opt.nesterov)),
                         {"constant": 0, "invscaling": 1, "adaptive": 2}[opt.lr_schedule], opt.power_t, 0.0)
        db[6:17] = (0.0, 1.0, int(opt.t) if adam else 0, self.t_, self._no_improvement_count, best0, bval,
                    0.0 if adam else float(opt.learning_rate), 0.0, 0.0, float(isinstance(self.best_loss_, np.float32)))
        L2 = 2 * L
        pt[0] = rs._bit_generator.ctypes.state_address
        if not _same_objs(w, sc.w_objs):
            pt[1:1 + L2] = [a.ctypes.data for a in w]
            sc.w_objs = list(w)
        kept_m = ms + (vs or [])
        if _same_objs(kept_m, sc.mo_objs):
            pt[1 + L2:1 + 2 * L2] = pt[1 + 3 * L2:1 + 4 * L2]
            if adam:
                pt[1 + 2 * L2:1 + 3 * L2] = pt[1 + 4 * L2:1 + 5 * L2]
        else:
            pt[1 + L2:1 + 2 * L2] = [a.ctypes.data for a in ms]
            if adam:
                pt[1 + 2 * L2:1 + 3 * L2] = [a.ctypes.data for a in vs]
        pt[1 + 3 * L2:1 + 4 * L2] = [a.ctypes.data for a in mso]
        if adam:
            pt[1 + 4 * L2:1 + 5 * L2] = [a.ctypes.data for a in vso]
        Xc, Yc = np.ascontiguousarray(Xv), np.ascontiguousarray(Yv, dtype=np.float64)
        rc = _l().shira_mlp_pf2(Xc.ctypes.data, Yc.ctypes.data, sc.ibp, sc.dbp, sc.pp)
        if rc != 0:
            raise RuntimeError(f"shira {type(self).__name__}: partial_fit rc {rc}")
        sc.mo_objs = mso + (vso or [])
        self._random_state = rs
        scalar = np.float32 if f32 and not act & LOGISTIC_OUT else np.float64
        i0 = o0 + L2
        n_iter, t_s, t_a, noimp, _, fin = ib[i0:i0 + 6].tolist()
        self.n_iter_, self.t_ = n_iter, t_s
        self.loss_curve_.extend(scalar(c) for c in db[22:22 + n_iter])
        self.loss_ = self.loss_curve_[-1]
        self._no_improvement_count = noimp
        best = float(db[23])
        if not (self.best_loss_ is not None and best == float(self.best_loss_)):
            self.best_loss_ = scalar(best)
            self.validation_scores_ = self.best_validation_score_ = None
        self.n_outputs_ = Yv.shape[1]
        if adam:
            opt.ms, opt.vs, opt.t = mso, vso, t_a
            opt.learning_rate = np.float64(_l().shira_mlp_adam_lr(float(opt.learning_rate_init), float(opt.beta_1),
                                                                   float(opt.beta_2), t_a))
        else:
            opt.velocities, opt.learning_rate = mso, float(db[21])
        if not fin:
            raise ValueError("Solver produced non-finite parameter weights. The input data may contain large values "
                             "and need to be preprocessed.")
        return True

    @classmethod
    def _shira_pnames(cls) -> tuple:
        names = cls.__dict__.get("_SHIRA_PNAMES")
        if names is None:
            names = tuple(cls._get_param_names())
            cls._SHIRA_PNAMES = names
        return names

    def _shira_params_now(self) -> tuple:
        d = self.__dict__
        return tuple(tuple(v) if isinstance(v, list) else v for v in (d.get(k, _MISSING) for k in self._shira_pnames()))

    def _shira_pf_route(self, X, y, sample_weight) -> bool:
        if sample_weight is not None or not hasattr(self, "coefs_"):
            return False
        sc = _PF_SCRATCH.get(self)
        if sc is None or sc.params is None:
            return False
        try:
            same = sc.params == self._shira_params_now()
        except (TypeError, ValueError):
            return False
        return bool(same) and self._shira_pf_fast(X, y, None)

    def _shira_pf_note(self) -> None:
        if hasattr(self, "coefs_"):
            self._pf_scratch(len(self.coefs_)).params = self._shira_params_now()

    def _shira_param_errors(self) -> None:
        _ = 0.5 * self.alpha
        if self.best_loss_ is not None:
            _ = self.loss_curve_[-1] > self.best_loss_ - self.tol
        _ = self._no_improvement_count > self.n_iter_no_change

    def _pf_scratch(self, L: int) -> _PFScratch:
        sc = _PF_SCRATCH.get(self)
        if sc is None or sc.L != L:
            sc = _PFScratch(L)
            _PF_SCRATCH[self] = sc
        return sc

    def _shira_lean_x(self, X) -> bool:
        if (type(X) is not np.ndarray or X.ndim != 2 or X.dtype not in (np.float64, np.float32)
                or not X.flags.c_contiguous or X.shape[0] < 1 or X.shape[1] != getattr(self, "n_features_in_", -1)
                or hasattr(self, "feature_names_in_")):
            return False
        cfg = get_config()
        if cfg.get("assume_finite", False) or cfg.get("array_api_dispatch", False):
            return False
        return _l().shira_nn_all_finite(X.ctypes.data, X.size, int(X.dtype == np.float32)) == 1

    def _shira_rng(self):
        rsd = self.random_state
        if rsd is None:
            rs, seed = np.random.mtrand._rand, -1
        elif isinstance(rsd, numbers.Integral) and not isinstance(rsd, bool):
            if not 0 <= int(rsd) <= 0xFFFFFFFF:
                return None, -1
            rs = self.__dict__.get("_shira_rs")
            if type(rs) is not np.random.RandomState:
                rs = np.random.RandomState(0)
                self._shira_rs = rs
            seed = int(rsd)
        elif type(rsd) is np.random.RandomState:
            rs, seed = rsd, -1
        else:
            return None, -1
        if type(rs._bit_generator).__name__ != "MT19937":
            return None, -1
        return rs, seed

    def _fit_lbfgs_cpp(self, X, y, units, sw, first_pass, n_out, sw32=False):
        from types import SimpleNamespace

        from sklearn.utils.optimize import _check_optimize_result
        f32, r32 = X.dtype == np.float32, False
        if not first_pass:
            _lbfgs_arch_check(self, units, n_out)
            w32 = self.coefs_[0].dtype == np.float32
            if f32 and not w32:
                X, f32 = X.astype(np.float64), False
            elif w32 and not f32:
                r32 = True
        P = sum(a * b for a, b in pairwise(units)) + sum(units[1:])
        self._random_state = check_random_state(self.random_state)
        st = self._random_state.get_state(legacy=True)
        key, pos = np.array(st[1], dtype=np.uint32), np.array([st[2]], dtype=np.int32)
        params = np.empty(P) if first_pass else _flat(self.coefs_ + self.intercepts_)
        init = np.empty(P)
        info, loss = np.zeros(4, dtype=np.int64), np.zeros(1)
        opt = np.array([float(self.max_iter), float(self.max_fun), float(self.tol), 2.220446049250313e-09,
                        float(self.alpha)])
        Yc = np.ascontiguousarray(y, dtype=np.float64)
        u = np.array(units, dtype=np.int32)
        act = self._shira_act(first_pass) | (SW32 if sw is not None and sw32 else 0)
        tail = (key.ctypes.data, pos.ctypes.data, int(first_pass), params.ctypes.data, init.ctypes.data,
                None if sw is None else sw.ctypes.data, opt.ctypes.data, _threads(), info.ctypes.data,
                loss.ctypes.data, None, 0, _park())
        if hasattr(X, "toarray"):
            ip, ix, dt, F = _csr(X)
            rc = _l().shira_mlp_fit_lbfgs_sparse(ip.ctypes.data, ix.ctypes.data, dt.ctypes.data,
                                                 1 if f32 else (2 if r32 else 0), X.shape[0], F, Yc.ctypes.data,
                                                 len(units) - 1, u.ctypes.data, act, *tail)
        elif f32:
            Xc = np.ascontiguousarray(X, dtype=np.float32)
            rc = _l().shira_mlp_fit_lbfgs_f32(Xc.ctypes.data, Yc.ctypes.data, Xc.shape[0], len(units) - 1,
                                              u.ctypes.data, act, *tail)
        else:
            Xc = np.ascontiguousarray(X, dtype=np.float64)
            fit = _l().shira_mlp_fit_lbfgs_r32 if r32 else _l().shira_mlp_fit_lbfgs
            rc = fit(Xc.ctypes.data, Yc.ctypes.data, Xc.shape[0], len(units) - 1, u.ctypes.data, act, *tail)
        if rc != 0:
            raise RuntimeError(f"shira {type(self).__name__}: lbfgs rc {rc}")
        self._random_state.set_state(("MT19937", key, int(pos[0]), st[3], st[4]))
        if first_pass:
            self.n_iter_, self.t_ = 0, 0
            self.n_layers_ = len(units)
            self.out_activation_ = self._shira_out_name()
            self._best_coefs, self._best_intercepts = _split(init, units, np.float32 if f32 else np.float64)
        self.n_outputs_ = n_out
        self._coef_indptr, self._intercept_indptr, start = [], [], 0
        for fi, fo in pairwise(units):
            self._coef_indptr.append((start, start + fi * fo, (fi, fo)))
            start += fi * fo
        for fo in units[1:]:
            self._intercept_indptr.append((start, start + fo))
            start += fo
        msgs = {0: "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
                1: "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
                2: "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT", 3: "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT",
                4: "ABNORMAL: "}
        res = SimpleNamespace(nit=int(info[0]), status=int(info[2]), message=msgs[int(info[3])])
        self.n_iter_ = _check_optimize_result("lbfgs", res, self.max_iter)
        self.loss_ = (np.float32 if f32 and (sw is None or sw32) and not act & LOGISTIC_OUT else np.float64)(loss[0])
        self.coefs_, self.intercepts_ = _split(params, units, np.float64)

    def _continuation_checks(self, X, y, units) -> tuple:
        assert len(self.coefs_) >= 1 and len(units) >= 3
        old = [self.coefs_[0].shape[0]] + [c.shape[1] for c in self.coefs_]
        if len(units) > len(old):
            raise TypeError("unsupported operand type(s) for -: 'float' and 'NoneType'")
        if len(units) < len(old):
            raise IndexError("list assignment index out of range")
        if units[-1] != old[-1]:
            if units[-1] == 1 and self.early_stopping:
                raise ValueError(f"y_true and y_pred have different number of output (1!={old[-1]})")
            if units[-1] == 1:
                y = np.repeat(y, old[-1], axis=1)
            elif old[-1] == 1:
                raise ValueError("matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc "
                                 f"signature (n?,k),(k,m?)->(n?,m?) (size {old[-1]} is different from {units[-1]})")
            else:
                nb = min(200, X.shape[0]) if self.batch_size == "auto" else int(np.clip(self.batch_size, 1,
                                                                                         X.shape[0]))
                raise ValueError(f"operands could not be broadcast together with shapes ({nb},{units[-1]}) "
                                 f"({nb},{old[-1]}) ")
        if self.early_stopping and self.validation_scores_ is None:
            raise AttributeError("'NoneType' object has no attribute 'append'")
        if not self.early_stopping and self.best_loss_ is None:
            raise TypeError("unsupported operand type(s) for -: 'NoneType' and 'float'")
        return old, y

    def _cont_state(self, incremental) -> dict:
        opt = self._optimizer if incremental and hasattr(self, "_optimizer") else None
        params = _flat(self.coefs_ + self.intercepts_)
        m, v = np.zeros_like(params), np.zeros_like(params)
        t_adam, lr = 0, 0.0
        if isinstance(opt, AdamOptimizer):
            m, v, t_adam = _flat(opt.ms), _flat(opt.vs), int(opt.t)
        elif isinstance(opt, SGDOptimizer):
            m, lr = _flat(opt.velocities), float(opt.learning_rate)
        best = np.inf if self.best_loss_ is None else float(self.best_loss_)
        bval = -np.inf if self.best_validation_score_ is None else float(self.best_validation_score_)
        cont = np.array([0.0, float(opt is not None), t_adam, self.t_, self._no_improvement_count, best, bval, lr,
                         0.0, 0.0, float(isinstance(self.best_loss_, np.float32))])
        return {"cont": cont, "params": params, "m": m, "v": v, "opt": opt}

    def _run(self, X, y, units, sw=None, state=None, incremental=False, n_out=None, sw32=False):
        n, L = X.shape[0], len(units) - 1
        f32 = X.dtype == np.float32
        act = self._shira_act(state is None)
        exact = not f32 and (os.environ.get("SHIRA_MLP_EXACT", "") == "1" or self._shira_exact_default(act))
        w32 = state is not None and not f32 and self.coefs_[0].dtype == np.float32
        engine, mode = (2, 0) if exact or w32 else (0, 1 if f32 else 0)
        wdtype = self.coefs_[0].dtype if state is not None else X.dtype
        P = sum(a * b for a, b in pairwise(units)) + sum(units[1:])
        opt = state["opt"] if state else None
        if state:
            params, m, v = state["params"], state["m"], state["v"]
            init = np.empty(P)
        else:
            params, m, v, init = (np.empty(P) for _ in range(4))
        max_iter = 1 if incremental else int(self.max_iter)
        curve, info, best = np.empty(max_iter), np.zeros(5, dtype=np.int64), np.zeros(1)
        vals, best_val = np.empty(max_iter), np.zeros(1)
        st = self._random_state.get_state(legacy=True)
        key, pos = np.array(st[1], dtype=np.uint32), np.array([st[2]], dtype=np.int32)
        u = np.array(units, dtype=np.int32)
        early = bool(self.early_stopping)
        n_fit = n
        if early:
            n_val = int(np.ceil(self.validation_fraction * n))
            self._shira_early_checks(y, n, n_val)
            if n_val < 2:
                raise ValueError("The validation set is too small. Increase 'validation_fraction' or the size of your "
                                 "dataset.")
            n_fit = n - n_val
        batch = min(200, n_fit) if self.batch_size == "auto" else int(np.clip(self.batch_size, 1, n_fit))
        if self.batch_size != "auto" and self.batch_size > n_fit:
            warnings.warn("Got `batch_size` less than 1 or larger than sample size. It is going to be clipped")
        sgd_run = isinstance(opt, SGDOptimizer) if opt is not None else self.solver == "sgd"
        if opt is None:
            hp = np.array([self.alpha, self.learning_rate_init, self.beta_1, self.beta_2, self.epsilon, self.tol])
        elif sgd_run:
            hp = np.array([self.alpha, opt.learning_rate_init, self.beta_1, self.beta_2, self.epsilon, self.tol])
        else:
            hp = np.array([self.alpha, opt.learning_rate_init, opt.beta_1, opt.beta_2, opt.epsilon, self.tol])
        sgd = None
        if sgd_run:
            o = opt
            sched = {"constant": 0, "invscaling": 1, "adaptive": 2}[o.lr_schedule if o else self.learning_rate]
            sgd = np.array([o.momentum if o else self.momentum, float(bool(o.nesterov if o else self.nesterovs_momentum)),
                            sched, o.power_t if o else self.power_t, 0.0])
        cont = state["cont"] if state else None
        if w32:
            o = opt
            kept = (o.ms[0] if isinstance(o, AdamOptimizer) else o.velocities[0]) if o is not None else None
            cont[8], cont[9] = 1.0, float(kept is not None and kept.dtype == np.float32)
        kept_b = None if opt is None else (opt.ms[-1] if isinstance(opt, AdamOptimizer) else opt.velocities[-1])
        bm64_kept = bool(f32 and kept_b is not None and kept_b.dtype == np.float64)
        bm64 = bm64_kept or bool(f32 and sw is not None and not sw32)
        wbits = (SW32 if sw is not None and sw32 else 0) | (BM64 if bm64_kept else 0)
        tail = (act | wbits, engine, mode, hp.ctypes.data, max_iter,
                int(self.n_iter_no_change), batch, int(bool(self.shuffle)), key.ctypes.data, pos.ctypes.data,
                _threads(), params.ctypes.data, m.ctypes.data, v.ctypes.data, curve.ctypes.data, info.ctypes.data,
                best.ctypes.data, init.ctypes.data, _park(), int(early), float(self.validation_fraction),
                vals.ctypes.data, best_val.ctypes.data, None if sw is None else sw.ctypes.data,
                None if sgd is None else sgd.ctypes.data, None if cont is None else cont.ctypes.data)
        if hasattr(X, "toarray"):
            ip, ix, dt, F = _csr(X)
            rc = _l().shira_mlp_fit_sparse(ip.ctypes.data, ix.ctypes.data, dt.ctypes.data, int(f32), n, F,
                                           y.ctypes.data, L, u.ctypes.data, *tail)
        else:
            rc = _l().shira_mlp_fit(X.ctypes.data, int(f32), y.ctypes.data, n, L, u.ctypes.data, *tail)
        if rc != 0:
            raise RuntimeError(f"shira {type(self).__name__}: engine rc {rc}")
        self._random_state.set_state(("MT19937", key, int(pos[0]), st[3], st[4]))
        self._set_fitted(X.dtype, units, params, m, v, init, curve, info, best[0],
                         (vals, float(best_val[0])) if early else None, None if sgd is None else float(sgd[4]),
                         cont=state is not None, incremental=incremental, opt=opt, hp=hp, wdtype=wdtype,
                         n_out=units[-1] if n_out is None else n_out,
                         loss32=f32 and (sw is None or sw32) and not act & LOGISTIC_OUT, bm64=bm64)

    def _set_fitted(self, dtype, units, params, m, v, init, curve, info, best, es=None, sgd_lr=None, cont=False,
                    incremental=False, opt=None, hp=None, wdtype=None, n_out=None, loss32=None, bm64=False):
        scalar = np.float32 if (dtype == np.float32 if loss32 is None else loss32) else np.float64
        wdtype = dtype if wdtype is None else wdtype
        self.n_outputs_ = units[-1] if n_out is None else n_out
        self.n_layers_ = len(units)
        if not cont:
            self.out_activation_ = self._shira_out_name()
        new_c, new_i = _split(params, units, wdtype)
        old = (self.coefs_ + self.intercepts_) if cont and not es else []
        if old and len(old) == len(new_c) + len(new_i) and all(a.shape == b.shape for a, b in zip(old, new_c + new_i)):
            for a, b in zip(old, new_c + new_i):
                np.copyto(a, b, casting="unsafe")
        else:
            self.coefs_, self.intercepts_ = new_c, new_i
        if es:
            self._best_coefs, self._best_intercepts = self.coefs_, self.intercepts_
        elif not cont:
            self._best_coefs, self._best_intercepts = _split(init, units, wdtype)
        n_iter, stopped = int(info[0]), bool(info[4])
        self.n_iter_, self.t_ = n_iter, int(info[1])
        new_curve = [scalar(c) for c in curve[:n_iter]]
        if cont:
            self.loss_curve_.extend(new_curve)
        else:
            self.loss_curve_ = new_curve
        self.loss_ = self.loss_curve_[-1]
        self._no_improvement_count = int(info[3])
        if es:
            self.best_loss_ = None
            if cont:
                self.validation_scores_.extend(float(x) for x in es[0][:n_iter])
            else:
                self.validation_scores_ = [float(x) for x in es[0][:n_iter]]
            self.best_validation_score_ = es[1]
        elif not (cont and self.best_loss_ is not None and float(best) == float(self.best_loss_)):
            self.best_loss_ = scalar(best)
            self.validation_scores_ = self.best_validation_score_ = None
        self._set_optimizer(units, dtype, m, v, info, sgd_lr, opt, hp, bm64)
        if self.verbose:
            for i, c in enumerate(new_curve):
                print("Iteration %d, loss = %.8f" % (i + 1, c))
                if es:
                    print("Validation score: %f" % self.validation_scores_[len(self.validation_scores_) - n_iter + i])
        if stopped and self.verbose:
            what = "Validation score" if es else "Training loss"
            print("%s did not improve more than tol=%f for %d consecutive epochs. Stopping."
                  % (what, self.tol, self.n_iter_no_change))
        if not stopped and n_iter == self.max_iter and not incremental:
            warnings.warn("Stochastic Optimizer: Maximum iterations (%d) reached and the optimization hasn't "
                          "converged yet." % self.max_iter, ConvergenceWarning)
        if not all(np.isfinite(w).all() for w in self.coefs_ + self.intercepts_):
            raise ValueError("Solver produced non-finite parameter weights. The input data may contain large values "
                             "and need to be preprocessed.")

    def _set_optimizer(self, units, dtype, m, v, info, sgd_lr, opt, hp, bm64=False):
        bdt = np.float64 if bm64 else dtype
        mc, mi = _split(m, units, dtype)
        mi = _split(m, units, bdt)[1]
        if opt is None and sgd_lr is not None:
            opt = SGDOptimizer(self.coefs_ + self.intercepts_, self.learning_rate_init, self.learning_rate,
                               self.momentum, self.nesterovs_momentum, self.power_t)
        elif opt is None:
            opt = AdamOptimizer(self.coefs_ + self.intercepts_, self.learning_rate_init, self.beta_1, self.beta_2,
                                self.epsilon)
        if isinstance(opt, SGDOptimizer):
            opt.velocities, opt.learning_rate = mc + mi, sgd_lr
        else:
            vc, vi = _split(v, units, dtype)
            vi = _split(v, units, bdt)[1]
            opt.ms, opt.vs, opt.t = mc + mi, vc + vi, int(info[2])
            opt.learning_rate = np.float64(_l().shira_mlp_adam_lr(float(opt.learning_rate_init), float(opt.beta_1),
                                                                   float(opt.beta_2), int(info[2])))
        self._optimizer = opt

    def _predict_sparse(self, X, units, u):
        return _predict_sparse_impl(self, X, units, u)

    def _forward_pass_fast(self, X, check_input=True):
        if check_input:
            X = validate_data(self, X, accept_sparse=["csr", "csc"], reset=False)
        units = [self.coefs_[0].shape[0]] + [c.shape[1] for c in self.coefs_]
        u = np.array(units, dtype=np.int32)
        if hasattr(X, "toarray"):
            return self._predict_sparse(X, units, u)
        native32 = X.dtype == np.float32 and all(c.dtype == np.float32 for c in self.coefs_ + self.intercepts_)
        as32 = not native32 and _predict32(self)
        if native32 or as32:
            f32 = np.ascontiguousarray(np.concatenate([c.ravel() for c in self.coefs_] + [b.ravel() for b in self.intercepts_]),
                                       dtype=np.float32)
            x32 = np.ascontiguousarray(X, dtype=np.float32)
            out = np.empty((x32.shape[0], units[-1]), dtype=np.float32)
            rc = _l().shira_mlp_predict32(x32.ctypes.data, x32.shape[0], len(units) - 1, u.ctypes.data,
                                          ACT[self.activation] | _out_bits(self),
                                          f32.ctypes.data, _threads(), out.ctypes.data,
                                          _park())
            if rc != 0:
                raise RuntimeError(f"shira {type(self).__name__}: predict rc {rc}")
            return out if native32 else out.astype(np.result_type(X.dtype, self.coefs_[0].dtype))
        flat = np.concatenate([c.ravel() for c in self.coefs_] + [b.ravel() for b in self.intercepts_])
        flat = np.ascontiguousarray(flat, dtype=np.float64)
        x64 = np.ascontiguousarray(X, dtype=np.float64)
        out = np.empty((x64.shape[0], units[-1]))
        rc = _l().shira_mlp_predict(x64.ctypes.data, x64.shape[0], len(units) - 1, u.ctypes.data,
                                    ACT[self.activation] | _out_bits(self), flat.ctypes.data,
                                    _threads(), out.ctypes.data, _park())
        if rc != 0:
            raise RuntimeError(f"shira {type(self).__name__}: predict rc {rc}")
        return out.astype(np.result_type(X.dtype, self.coefs_[0].dtype), copy=False)


class MLPRegressor(_MLPBase, _StockMLPRegressor):
    __doc__ = _StockMLPRegressor.__doc__
    _SHIRA_LOSSES = ("squared_error", "poisson")

    def _shira_act(self, first_pass):
        return _act_code(self.activation, _exp_out(self, first_pass), self.loss == "poisson")

    def _shira_exact_default(self, act):
        return bool(act & (EXP_OUT | POISSON_LOSS)) and _poisson_exact()

    def _shira_out_name(self):
        return "exp" if self.loss == "poisson" else "identity"

    def partial_fit(self, X, y, sample_weight=None):
        return self._fit(X, y, sample_weight=sample_weight, incremental=True)

    _shira_pf_stock = _fit_context(prefer_skip_nested_validation=True)(partial_fit)

    def _shira_pf_entry(self, X, y, sample_weight=None):
        if self._shira_pf_route(X, y, sample_weight):
            return self
        out = self._shira_pf_stock(X, y, sample_weight=sample_weight)
        self._shira_pf_note()
        return out

    _shira_pf_entry.__doc__ = _StockMLPRegressor.partial_fit.__doc__
    _shira_pf_entry.__name__ = _shira_pf_entry.__qualname__ = "partial_fit"
    partial_fit = available_if(lambda est: est._check_solver)(_shira_pf_entry)

    def _shira_lean_xy(self, X, y):
        if not self._shira_lean_x(X):
            return None
        if (type(y) is not np.ndarray or y.ndim != 1 or len(y) != X.shape[0] or not y.flags.c_contiguous
                or (y.dtype.kind != "i" and y.dtype not in (np.float64, np.float32))):
            return None
        if y.dtype.kind == "f" and _l().shira_nn_all_finite(y.ctypes.data, len(y), int(y.dtype == np.float32)) != 1:
            return None
        return X, y

    def _shira_early_checks(self, y, n, n_val):
        return None


class MLPClassifier(_MLPBase, _StockMLPClassifier):
    __doc__ = _StockMLPClassifier.__doc__
    _SHIRA_LOSSES = ("log_loss",)

    def _shira_softmax(self, first_pass):
        if first_pass:
            return self._label_binarizer.y_type_ == "multiclass"
        return self.out_activation_ == "softmax"

    def _shira_act(self, first_pass):
        one = ONE_CLASS if len(self.classes_) == 1 else 0
        return ACT[self.activation] | LOG_LOSS | (SOFTMAX_OUT if self._shira_softmax(first_pass) else LOGISTIC_OUT) | one

    def _shira_exact_default(self, act):
        return False

    def _shira_out_name(self):
        return "softmax" if self._label_binarizer.y_type_ == "multiclass" else "logistic"

    def _shira_lean_xy(self, X, y):
        return None

    def _validate_input(self, X, y, incremental, reset):
        lb = getattr(self, "_label_binarizer", None)
        cls = getattr(self, "classes_", None)
        if (incremental and not self.warm_start and not reset and isinstance(y, np.ndarray) and y.ndim == 1
                and y.dtype.kind in "iub" and y.dtype != np.uint64 and cls is not None and lb is not None
                and isinstance(cls, np.ndarray) and cls.dtype.kind in "iu" and cls.dtype != np.uint64 and len(cls) >= 2
                and lb.y_type_ in ("binary", "multiclass") and not lb.sparse_output and lb.neg_label == 0
                and lb.pos_label == 1):
            if self._shira_lean_x(X) and len(y) == X.shape[0]:
                Xv, yv = X, y
            else:
                Xv, yv = validate_data(self, X, y, accept_sparse=["csr", "csc"], multi_output=True,
                                       dtype=(np.float64, np.float32), reset=reset)
            if yv.ndim == 1:
                K = len(cls)
                w = 1 if lb.y_type_ == "binary" else K
                if w == 1 and K != 2:
                    return super()._validate_input(X, y, incremental, reset)
                yi = np.ascontiguousarray(yv, dtype=np.int64)
                ci = np.ascontiguousarray(cls, dtype=np.int64)
                out = np.empty((len(yi), w))
                if _l().shira_nn_label_map(yi.ctypes.data, len(yi), ci.ctypes.data, K, w, out.ctypes.data) == -1:
                    return Xv, out
        return super()._validate_input(X, y, incremental, reset)

    def partial_fit(self, X, y, sample_weight=None, classes=None):
        if not _same_classes(self, classes) and _check_partial_fit_first_call(self, classes):
            self._label_binarizer = LabelBinarizer()
            if type_of_target(y).startswith("multilabel"):
                self._label_binarizer.fit(y)
            else:
                self._label_binarizer.fit(classes)
        return self._fit(X, y, sample_weight=sample_weight, incremental=True)

    _shira_pf_stock = _fit_context(prefer_skip_nested_validation=True)(partial_fit)

    def _shira_pf_entry(self, X, y, sample_weight=None, classes=None):
        if (classes is None or _same_classes(self, classes)) and self._shira_pf_route(X, y, sample_weight):
            return self
        out = self._shira_pf_stock(X, y, sample_weight=sample_weight, classes=classes)
        self._shira_pf_note()
        return out

    _shira_pf_entry.__doc__ = _StockMLPClassifier.partial_fit.__doc__
    _shira_pf_entry.__name__ = _shira_pf_entry.__qualname__ = "partial_fit"
    partial_fit = available_if(lambda est: est._check_solver())(_shira_pf_entry)

    def _predict(self, X, check_input=True):
        y_pred = self._forward_pass_fast(X, check_input=check_input)
        if self.n_outputs_ == 1:
            y_pred = y_pred.ravel()
        lb = self._label_binarizer
        if (lb.y_type_ == "multiclass" and not lb.sparse_input_ and isinstance(y_pred, np.ndarray)
                and y_pred.ndim == 2 and y_pred.dtype == np.float64 and y_pred.flags.c_contiguous and len(y_pred)):
            idx = np.empty(len(y_pred), dtype=np.int64)
            rc = _l().shira_nn_argmax_rows(y_pred.ctypes.data, y_pred.shape[0], y_pred.shape[1], idx.ctypes.data,
                                           _threads())
            if rc != 0:
                raise RuntimeError(f"shira MLPClassifier: argmax rc {rc}")
            return np.asarray(lb.classes_).take(idx, mode="clip")
        return lb.inverse_transform(y_pred)

    def _shira_early_checks(self, y, n, n_val):
        if y.shape[1] == 1:
            col = np.asarray(y[:, 0], dtype=bool)
            names = np.array([str(v) for v in (False, True)])
            counts = np.array([int(np.sum(~col)), int(np.sum(col))])
            present = counts > 0
            classes, counts = names[present], counts[present]
            if np.min(counts) < 2:
                raise ValueError("The least populated classes in y have only 1 member, which is too few. The minimum"
                                 " number of groups for any class cannot be less than 2. Classes with too few members"
                                 " are: %s" % (classes[counts < 2].tolist()))
            if n - n_val < len(classes):
                raise ValueError("The train_size = %d should be greater or equal to the number of classes = %d"
                                 % (n - n_val, len(classes)))
            if n_val < len(classes):
                raise ValueError("The test_size = %d should be greater or equal to the number of classes = %d"
                                 % (n_val, len(classes)))
        if self.classes_.dtype.kind in "OSU" and self._label_binarizer.y_type_ != "multilabel-indicator":
            if n_val < 2:
                return
            raise TypeError("ufunc 'isnan' not supported for the input types, and the inputs could not be safely "
                            "coerced to any supported types according to the casting rule ''safe''")


def _same_classes(est, classes) -> bool:
    cls = getattr(est, "classes_", None)
    if classes is None or cls is None:
        return False
    try:
        c = np.asarray(classes)
    except Exception:
        return False
    return c.ndim == 1 and c.shape == np.shape(cls) and c.dtype.kind in "iub" and np.asarray(cls).dtype.kind in "iub" \
        and bool(np.array_equal(c, cls))


def _predict_sparse_impl(est, X, units, u):
    native32 = X.dtype == np.float32 and all(c.dtype == np.float32 for c in est.coefs_ + est.intercepts_)
    dtype = np.float32 if native32 else np.float64
    ip, ix, dt, F = _csr(X)
    dt = np.ascontiguousarray(dt, dtype=dtype)
    flat = np.ascontiguousarray(np.concatenate([c.ravel() for c in est.coefs_] + [b.ravel() for b in est.intercepts_]),
                                dtype=dtype)
    out = np.empty((X.shape[0], units[-1]), dtype=dtype)
    rc = _l().shira_mlp_predict_sparse(ip.ctypes.data, ix.ctypes.data, dt.ctypes.data, int(native32), X.shape[0], F,
                                       len(units) - 1, u.ctypes.data,
                                       ACT[est.activation] | _out_bits(est), flat.ctypes.data,
                                       _threads(), out.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"shira MLPRegressor: sparse predict rc {rc}")
    return out if native32 else out.astype(np.result_type(X.dtype, est.coefs_[0].dtype), copy=False)


def fit_many(estimators: list, X, y, slices: list, workers: int | None = None) -> list:
    if len(estimators) != len(slices) or not estimators:
        raise ValueError("fit_many: one slice per estimator")
    e0 = estimators[0]
    keys = ("hidden_layer_sizes", "activation", "solver", "alpha", "batch_size", "learning_rate_init", "max_iter",
            "shuffle", "tol", "n_iter_no_change", "beta_1", "beta_2", "epsilon", "early_stopping", "loss", "warm_start",
            "learning_rate", "momentum", "nesterovs_momentum", "power_t")
    for e in estimators:
        if not isinstance(e, (MLPRegressor, MLPClassifier)) or type(e) is not type(e0):
            raise TypeError("fit_many: estimators must be shira MLPRegressor or MLPClassifier, all of one class")
        if any(getattr(e, k) != getattr(e0, k) for k in keys):
            raise NotImplementedError("fit_many: the estimators differ in a training setting (not covered yet)")
        if e.random_state is None:
            raise NotImplementedError("fit_many: random_state=None (give each fold its own seed)")
        e._validate_params()
    rs_ids = [id(e.random_state) for e in estimators if isinstance(e.random_state, np.random.RandomState)]
    if len(set(rs_ids)) != len(rs_ids):
        raise NotImplementedError("fit_many: two folds share one RandomState (their draws would depend on the order)")
    name = type(e0).__name__
    why = (_not_covered(e0) or ("early_stopping=True in fit_many" if e0.early_stopping else None)
           or ("solver='lbfgs' in fit_many" if e0.solver == "lbfgs" else None))
    if why:
        raise NotImplementedError(f"shira {name}: {why} is not covered yet")
    first = [not hasattr(e, "coefs_") or not e.warm_start for e in estimators]
    if isinstance(e0, MLPClassifier):
        return _fit_many_classifier(estimators, first, X, y, slices, workers)
    Xv, yv = e0._validate_input(X, y, False, reset=first[0])
    if hasattr(Xv, "toarray"):
        raise NotImplementedError("shira MLPRegressor: sparse X in fit_many is not covered yet")
    Xv = np.ascontiguousarray(Xv)
    yv = np.ascontiguousarray((yv.reshape(-1, 1) if yv.ndim == 1 else yv), dtype=np.float64)
    for k, e in enumerate(estimators[1:], 1):
        e._validate_input(X, y, False, reset=first[k])
    units = _fit_many_units(e0, Xv.shape[1], yv.shape[1])
    for k, e in enumerate(estimators):
        if first[k]:
            continue
        old, yk = e._continuation_checks(Xv, yv, units)
        if old != units or yk.shape != yv.shape or Xv.dtype != e.coefs_[0].dtype:
            raise NotImplementedError("fit_many: a continued fold with another architecture, target width or dtype "
                                      "is not covered yet")
    se = _fit_many_slices(slices, Xv.shape[0])
    exps = {_exp_out(e, first[k]) for k, e in enumerate(estimators)}
    if len(exps) != 1:
        raise NotImplementedError("fit_many: folds with different output activations (a loss change on some "
                                  "continued folds) are not covered yet")
    exp_out = exps.pop()
    f32 = Xv.dtype == np.float32
    exact = not f32 and (os.environ.get("SHIRA_MLP_EXACT", "") == "1" or (
        (e0.loss == "poisson" or exp_out) and _poisson_exact()))
    _fit_many_call(estimators, first, Xv, yv, units, se, workers,
                   _act_code(e0.activation, exp_out, e0.loss == "poisson"), exact)
    return estimators


def _fit_many_units(e0, p: int, n_out: int) -> list:
    hidden = e0.hidden_layer_sizes
    hidden = list(hidden) if hasattr(hidden, "__iter__") else [hidden]
    return [p] + [int(h) for h in hidden] + [n_out]


def _fit_many_slices(slices: list, n_total: int) -> list:
    se = []
    for s in slices:
        a, b = (s.start or 0, n_total if s.stop is None else s.stop) if isinstance(s, slice) else s
        if isinstance(s, slice) and s.step not in (None, 1):
            raise NotImplementedError("fit_many: slices must be contiguous")
        se.append((int(a), int(b)))
    if any(b - a < 1 or a < 0 or b > n_total for a, b in se):
        raise ValueError("fit_many: a slice is empty or out of range")
    return se


def _fit_many_classifier(estimators: list, first: list, X, y, slices: list, workers) -> list:
    Xa = np.asarray(X)
    if Xa.dtype not in (np.float32, np.float64):
        Xa = Xa.astype(np.float64)
    if hasattr(X, "toarray") or Xa.ndim != 2:
        raise NotImplementedError("shira MLPClassifier: sparse or non-2D X in fit_many is not covered yet")
    Xv = np.ascontiguousarray(Xa)
    ya = np.asarray(y)
    se = _fit_many_slices(slices, Xv.shape[0])
    groups: dict = {}
    for k, e in enumerate(estimators):
        a, b = se[k]
        _, Yk = e._validate_input(Xv[a:b], ya[a:b], False, reset=first[k])
        Yk = np.asarray(Yk, dtype=np.float64).reshape(b - a, -1)
        key = (tuple(e.classes_.tolist()), e._label_binarizer.y_type_, Yk.shape[1])
        groups.setdefault(key, []).append((k, Yk))
    for key, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0][0])):
        ks = [k for k, _ in members]
        Yg = np.zeros((Xv.shape[0], key[2]))
        for k, Yk in members:
            a, b = se[k]
            Yg[a:b] = Yk
        ests = [estimators[k] for k in ks]
        units = _fit_many_units(ests[0], Xv.shape[1], key[2])
        for j, e in enumerate(ests):
            if first[ks[j]]:
                continue
            a, b = se[ks[j]]
            old, yk = e._continuation_checks(Xv[a:b], Yg[a:b], units)
            if old != units or yk.shape != Yg[a:b].shape or Xv.dtype != e.coefs_[0].dtype:
                raise NotImplementedError("fit_many: a continued fold with another architecture, target width or dtype "
                                          "is not covered yet")
        acts = {e._shira_act(first[ks[j]]) for j, e in enumerate(ests)}
        if len(acts) != 1:
            raise NotImplementedError("fit_many: folds of one class set with different output activations")
        act = acts.pop()
        f32 = Xv.dtype == np.float32
        exact = not f32 and (os.environ.get("SHIRA_MLP_EXACT", "") == "1" or ests[0]._shira_exact_default(act))
        _fit_many_call(ests, [first[k] for k in ks], Xv, np.ascontiguousarray(Yg), units, [se[k] for k in ks],
                       workers, act, exact)
    return estimators


def _fit_many_call(estimators: list, first: list, Xv, yv, units: list, se: list, workers, act: int, exact: bool) -> None:
    e0 = estimators[0]
    K, L, n_total = len(estimators), len(units) - 1, Xv.shape[0]
    start = np.array([a for a, _ in se], dtype=np.int64)
    count = np.array([b - a for a, b in se], dtype=np.int64)
    if e0.batch_size == "auto":
        batch = np.minimum(200, count).astype(np.int64)
    else:
        batch = np.clip(int(e0.batch_size), 1, count).astype(np.int64)
    f32 = Xv.dtype == np.float32
    engine, mode = (2, 0) if exact else (0, 1 if f32 else 0)
    P = sum(a * b for a, b in pairwise(units)) + sum(units[1:])
    params, m, v, init = (np.empty((K, P)) for _ in range(4))
    curves, infos, best = np.empty((K, e0.max_iter)), np.zeros((K, 5), dtype=np.int64), np.zeros(K)
    states = []
    for e in estimators:
        e._random_state = check_random_state(e.random_state)
        states.append(e._random_state.get_state(legacy=True))
    keys_a = np.ascontiguousarray(np.stack([np.asarray(st[1], dtype=np.uint32) for st in states]))
    pos_a = np.array([st[2] for st in states], dtype=np.int32)
    u = np.array(units, dtype=np.int32)
    hp = np.array([e0.alpha, e0.learning_rate_init, e0.beta_1, e0.beta_2, e0.epsilon, e0.tol])
    sgds = None
    if e0.solver == "sgd":
        sched = {"constant": 0, "invscaling": 1, "adaptive": 2}[e0.learning_rate]
        sgds = np.tile(np.array([e0.momentum, float(bool(e0.nesterovs_momentum)), sched, e0.power_t, 0.0]), (K, 1))
    conts = None
    if not all(first):
        conts = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0, np.inf, -np.inf, 0.0, 0.0, 0.0, 0.0]), (K, 1))
        for k, e in enumerate(estimators):
            if not first[k]:
                stk = e._cont_state(False)
                conts[k], params[k], m[k], v[k] = stk["cont"], stk["params"], stk["m"], stk["v"]
    h = _l()
    rc = h.shira_mlp_fit_many(K, Xv.ctypes.data, int(f32), yv.ctypes.data, n_total, L, u.ctypes.data, act, engine,
                              mode, hp.ctypes.data, int(e0.max_iter),
                              int(e0.n_iter_no_change), start.ctypes.data, count.ctypes.data, batch.ctypes.data,
                              int(bool(e0.shuffle)), keys_a.ctypes.data, pos_a.ctypes.data,
                              int(workers or _threads()), params.ctypes.data, m.ctypes.data, v.ctypes.data,
                              curves.ctypes.data, infos.ctypes.data, best.ctypes.data, init.ctypes.data, _park(),
                              None if sgds is None else sgds.ctypes.data, None if conts is None else conts.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"shira {type(e0).__name__} fit_many: engine rc {rc}")
    for k, e in enumerate(estimators):
        st = states[k]
        e._random_state.set_state(("MT19937", keys_a[k], int(pos_a[k]), st[3], st[4]))
        e._set_fitted(Xv.dtype, units, params[k], m[k], v[k], init[k], curves[k], infos[k], best[k],
                      sgd_lr=None if sgds is None else float(sgds[k, 4]), cont=not first[k], hp=hp,
                      loss32=f32 and not act & LOGISTIC_OUT)
