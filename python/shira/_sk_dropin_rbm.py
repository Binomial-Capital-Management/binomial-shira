from __future__ import annotations

import ctypes
import os
import time

import numpy as np
import scipy.sparse as sp
from sklearn import config_context
from sklearn.base import _fit_context
from sklearn.neural_network import BernoulliRBM as _StockBernoulliRBM
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._sk_dropin_mlp import _csr, _park, _threads

_DONE: list = []
_F64, _F32 = np.dtype(np.float64), np.dtype(np.float32)
_NONFINITE = -5
_META = ("n_features_in_", "feature_names_in_")


def _l():
    from ._lib import lib
    h = lib()
    if not _DONE:
        P, I64, I32, D = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
        h.shira_rbm_fit.argtypes = [P, P, P, I64, I64, I32, I64, D, I64, I32, P, P, P, P, I32, I32, P, P, P, P, I32,
                                    I32]
        h.shira_rbm_partial_fit.argtypes = [P, P, P, I64, I64, I64, D, I64, P, P, P, P, I32, I32, P, P, P, P, I32,
                                            I32]
        h.shira_rbm_transform.argtypes = [P, P, P, I64, I64, I32, I64, P, P, P, I32, I32]
        h.shira_rbm_gibbs.argtypes = [P, I64, I64, I32, I64, P, P, P, P, P, P, P, P, I32, I32]
        h.shira_rbm_score_samples.argtypes = [P, P, P, I64, I64, I32, I64, P, P, P, P, P, P, P, P, I32, I32]
        for f in ("shira_rbm_fit", "shira_rbm_partial_fit", "shira_rbm_transform", "shira_rbm_gibbs",
                  "shira_rbm_score_samples"):
            getattr(h, f).restype = ctypes.c_int
        _DONE.append(True)
    return h


def _mode() -> int:
    return 1 if os.environ.get("SHIRA_RBM_EXACT", "") == "1" else 0


def _ok(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed with code {rc}")


def _lean_validate(est, X, **kw):
    with config_context(assume_finite=True):
        return validate_data(est, X, **kw)


def _raise_stock(est, X, meta: dict, **kw) -> None:
    for k in _META:
        est.__dict__.pop(k, None)
    est.__dict__.update(meta)
    with config_context(assume_finite=False):
        validate_data(est, X, **kw)
    raise ValueError("Input X contains NaN or infinity.")


def _meta(est) -> dict:
    return {k: est.__dict__[k] for k in _META if k in est.__dict__}


class _MT:

    def __init__(self, rs: np.random.RandomState) -> None:
        assert isinstance(rs, np.random.RandomState), "check_random_state returns a RandomState"
        st = rs.get_state(legacy=True)
        if st[0] != "MT19937":
            rs = np.random.RandomState(int(rs.randint(0, 2**31 - 1)))
            st = rs.get_state(legacy=True)
        self.rs = rs
        self.key = np.array(st[1], dtype=np.uint32)
        self.pos = np.array([st[2]], dtype=np.int32)
        self.has_gauss = np.array([st[3]], dtype=np.int32)
        self.gauss = np.array([st[4]], dtype=np.float64)
        assert self.key.shape == (624,), "unexpected MT19937 key"

    def args(self) -> list:
        return [self.key.ctypes.data, self.pos.ctypes.data, self.has_gauss.ctypes.data, self.gauss.ctypes.data]

    def back(self) -> None:
        self.rs.set_state(("MT19937", self.key, int(self.pos[0]), int(self.has_gauss[0]), float(self.gauss[0])))


def _x_parts(X, dtype) -> tuple:
    assert dtype in (_F64, _F32), "the engine computes in float64 or float32"
    if sp.issparse(X):
        ip, ix, vals, _ = _csr(X)
        return np.ascontiguousarray(vals, dtype=dtype), ip, ix
    return np.ascontiguousarray(X, dtype=dtype), None, None


def _ptr(a) -> int | None:
    return None if a is None else a.ctypes.data


def _all_f32(*arrays) -> bool:
    return all(a.dtype == _F32 for a in arrays)


class BernoulliRBM(_StockBernoulliRBM):
    __doc__ = _StockBernoulliRBM.__doc__


    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y=None):
        meta, kw = _meta(self), {"accept_sparse": "csr", "dtype": (np.float64, np.float32)}
        raw, X = X, _lean_validate(self, X, **kw)
        rng = check_random_state(self.random_state)
        n_hidden, n_feat, dt = int(self.n_components), X.shape[1], X.dtype
        assert dt in (_F64, _F32), "validate_data keeps float64 or float32"
        arrays = (np.empty((n_hidden, n_feat), dtype=dt, order="F"), np.zeros(n_hidden, dtype=dt),
                  np.zeros(n_feat, dtype=dt), np.zeros((self.batch_size, n_hidden), dtype=dt))
        parts = _x_parts(X, dt)
        first = self._shira_fit_call(parts, X.shape[0], rng, 0 if self.verbose else int(self.n_iter), 1, arrays)
        if first == _NONFINITE:
            _raise_stock(self, raw, meta, **kw)
        self.components_, self.intercept_hidden_, self.intercept_visible_, self.h_samples_ = arrays
        self._n_features_out = self.components_.shape[0]
        if not self.verbose:
            return self
        begin = time.time()
        for iteration in range(1, int(self.n_iter) + 1):
            _ok(self._shira_fit_call(parts, X.shape[0], rng, 1, 0, arrays), "shira_rbm_fit")
            end = time.time()
            print("[%s] Iteration %d, pseudo-likelihood = %.2f, time = %.2fs"
                  % (type(self).__name__, iteration, self.score_samples(X).mean(), end - begin))
            begin = end
        return self

    def _shira_fit_call(self, parts: tuple, n: int, rng, n_iter: int, init: int, arrays: tuple) -> int:
        vals, ip, ix = parts
        comp, ih, iv, hs = arrays
        assert comp.flags.f_contiguous and hs.flags.c_contiguous, "fit creates these layouts"
        mt = _MT(rng)
        rc = _l().shira_rbm_fit(
            _ptr(vals), _ptr(ip), _ptr(ix), n, comp.shape[1], int(comp.dtype == _F32), comp.shape[0],
            float(self.learning_rate), int(self.batch_size), int(n_iter), *mt.args(), _mode(), _threads(),
            _ptr(comp), _ptr(ih), _ptr(iv), _ptr(hs), int(init), _park())
        if rc == _NONFINITE:
            return rc
        _ok(rc, "shira_rbm_fit")
        mt.back()
        return 0


    @_fit_context(prefer_skip_nested_validation=True)
    def partial_fit(self, X, y=None):
        first_pass = not hasattr(self, "components_")
        meta, kw = _meta(self), {"accept_sparse": "csr", "dtype": np.float64, "reset": first_pass}
        raw, X = X, _lean_validate(self, X, **kw)
        rs = self.random_state_ if hasattr(self, "random_state_") else check_random_state(self.random_state)
        n_hidden, mask = int(self.n_components), 0
        made = {}
        if not hasattr(self, "components_"):
            made["components_"] = np.empty((n_hidden, X.shape[1]), dtype=np.float64, order="F")
            mask |= 1
        if not hasattr(self, "intercept_hidden_"):
            made["intercept_hidden_"] = np.zeros(n_hidden)
            mask |= 2
        if not hasattr(self, "intercept_visible_"):
            made["intercept_visible_"] = np.zeros(X.shape[1])
            mask |= 4
        if not hasattr(self, "h_samples_"):
            made["h_samples_"] = np.zeros((self.batch_size, n_hidden))
            mask |= 8
        arrays = tuple(made[k] if k in made else getattr(self, k)
                       for k in ("components_", "intercept_hidden_", "intercept_visible_", "h_samples_"))
        rc, new_hs = self._shira_minibatch(X, rs, mask, arrays)
        if rc == _NONFINITE:
            _raise_stock(self, raw, meta, **kw)
        self.random_state_ = rs
        self.__dict__.update(made)
        if "components_" in made:
            self._n_features_out = self.components_.shape[0]
        self.h_samples_ = new_hs

    def _fit(self, v_pos, rng):
        arrays = (self.components_, self.intercept_hidden_, self.intercept_visible_, self.h_samples_)
        rc, new_hs = self._shira_minibatch(v_pos, rng, 0, arrays)
        if rc == _NONFINITE:
            raise ValueError("Input X contains NaN or infinity.")
        self.h_samples_ = new_hs

    def _shira_minibatch(self, X, rng, mask: int, arrays: tuple) -> tuple:
        comp, ih, iv, hs = arrays
        native = (comp.dtype == _F64 and ih.dtype == _F64 and iv.dtype == _F64 and comp.flags.f_contiguous
                  and ih.flags.c_contiguous and iv.flags.c_contiguous
                  and comp.flags.writeable and ih.flags.writeable and iv.flags.writeable)
        c64 = comp if native else np.asfortranarray(comp, dtype=np.float64).copy(order="F")
        ih64 = ih if native else np.array(ih, dtype=np.float64)
        iv64 = iv if native else np.array(iv, dtype=np.float64)
        hs64 = np.array(hs, dtype=np.float64, order="C")
        assert hs64.ndim == 2 and hs64.shape[1] == c64.shape[0], "h_samples_ does not match components_"
        vals, ip, ix = _x_parts(X, _F64)
        mt = _MT(rng)
        rc = _l().shira_rbm_partial_fit(
            _ptr(vals), _ptr(ip), _ptr(ix), X.shape[0], c64.shape[1], c64.shape[0], float(self.learning_rate),
            hs64.shape[0], *mt.args(), _mode(), _threads(), _ptr(c64), _ptr(ih64), _ptr(iv64), _ptr(hs64), int(mask),
            _park())
        if rc == _NONFINITE:
            return rc, None
        _ok(rc, "shira_rbm_partial_fit")
        mt.back()
        if not native:
            comp[...] = c64
            ih[...] = ih64
            iv[...] = iv64
        return 0, (hs64 if comp.dtype == _F64 else hs64.astype(comp.dtype))


    def transform(self, X):
        check_is_fitted(self)
        kw = {"accept_sparse": "csr", "reset": False, "dtype": (np.float64, np.float32)}
        out = self._shira_hiddens(_lean_validate(self, X, **kw))
        if out is None:
            _raise_stock(self, X, _meta(self), **kw)
        return out

    transform.__doc__ = _StockBernoulliRBM.transform.__doc__

    def _mean_hiddens(self, v):
        out = self._shira_hiddens(v)
        if out is None:
            raise ValueError("Input X contains NaN or infinity.")
        return out

    def _shira_hiddens(self, v):
        comp, ih = self.components_, self.intercept_hidden_
        v = v if sp.issparse(v) else np.asarray(v)
        one_row = (not sp.issparse(v)) and v.ndim == 1
        v = v.reshape(1, -1) if one_row else v
        f32 = v.dtype == _F32 and _all_f32(comp, ih)
        dt = _F32 if f32 else _F64
        vals, ip, ix = _x_parts(v, dt)
        c = np.asfortranarray(comp, dtype=dt)
        b = np.ascontiguousarray(ih, dtype=dt)
        out = np.empty((v.shape[0], c.shape[0]), dtype=dt)
        rc = _l().shira_rbm_transform(_ptr(vals), _ptr(ip), _ptr(ix), v.shape[0], c.shape[1], int(f32), c.shape[0],
                                      _ptr(c), _ptr(b), _ptr(out), _threads(), _mode())
        if rc == _NONFINITE:
            return None
        _ok(rc, "shira_rbm_transform")
        want = np.result_type(v.dtype, comp.dtype)
        out = out.astype(want) if want == _F32 and out.dtype != _F32 else out
        return out[0] if one_row else out


    def gibbs(self, v):
        check_is_fitted(self)
        if not hasattr(self, "random_state_"):
            self.random_state_ = check_random_state(self.random_state)
        comp, ih, iv = self.components_, self.intercept_hidden_, self.intercept_visible_
        v = v.toarray() if sp.issparse(v) else np.asarray(v)
        one_row = v.ndim == 1
        v = v.reshape(1, -1) if one_row else v
        f32 = v.dtype == _F32 and _all_f32(comp, ih, iv)
        dt = _F32 if f32 else _F64
        vv = np.ascontiguousarray(v, dtype=dt)
        c = np.asfortranarray(comp, dtype=dt)
        bh, bv = np.ascontiguousarray(ih, dtype=dt), np.ascontiguousarray(iv, dtype=dt)
        out = np.empty((vv.shape[0], c.shape[1]), dtype=np.bool_)
        mt = _MT(self.random_state_)
        rc = _l().shira_rbm_gibbs(_ptr(vv), vv.shape[0], c.shape[1], int(f32), c.shape[0], _ptr(c), _ptr(bh),
                                  _ptr(bv), *mt.args(), _ptr(out), _threads(), _mode())
        _ok(rc, "shira_rbm_gibbs")
        mt.back()
        return out[0] if one_row else out


    def score_samples(self, X):
        check_is_fitted(self)
        kw = {"accept_sparse": "csr", "reset": False}
        v = _lean_validate(self, X, **kw)
        rng = check_random_state(self.random_state)
        comp, ih, iv = self.components_, self.intercept_hidden_, self.intercept_visible_
        sparse = sp.issparse(v)
        f32 = v.dtype == _F32 and _all_f32(comp, ih, iv)
        dt = _F32 if f32 else _F64
        vals, ip, ix = _x_parts(v, dt)
        c = np.asfortranarray(comp, dtype=dt)
        bh, bv = np.ascontiguousarray(ih, dtype=dt), np.ascontiguousarray(iv, dtype=dt)
        out = np.empty(v.shape[0], dtype=np.float64)
        mt = _MT(rng)
        rc = _l().shira_rbm_score_samples(_ptr(vals), _ptr(ip), _ptr(ix), v.shape[0], c.shape[1], int(f32),
                                          c.shape[0], _ptr(c), _ptr(bh), _ptr(bv), *mt.args(), _ptr(out), _threads(),
                                          _mode())
        if rc == _NONFINITE:
            _raise_stock(self, X, _meta(self), **kw)
        _ok(rc, "shira_rbm_score_samples")
        mt.back()
        want = _F64 if sparse else np.result_type(v.dtype, comp.dtype)
        return out.astype(_F32) if want == _F32 else out
