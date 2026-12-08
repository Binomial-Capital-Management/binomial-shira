from __future__ import annotations

import ctypes
import logging
import os
from typing import Any

import numpy as np

from . import _lib as _shlib

LOG = logging.getLogger("shira.sklearn")
WALK = {"DecisionTreeRegressor", "DecisionTreeClassifier", "ExtraTreeRegressor", "ExtraTreeClassifier",
        "RandomForestRegressor", "RandomForestClassifier", "ExtraTreesRegressor", "ExtraTreesClassifier"}
GB = {"GradientBoostingRegressor", "GradientBoostingClassifier"}
_P, _I32, _I64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
KEY = "_shira_walk"


def _sk_divides() -> bool:
    import sklearn

    parts = (sklearn.__version__.split(".") + ["0"])[:2]
    major, minor = int(parts[0]), int("".join(ch for ch in parts[1] if ch.isdigit()) or 0)
    return (major, minor) < (1, 4)


_SK_DIVIDES = _sk_divides()


class _SkWalk(ctypes.Structure):
    _fields_ = [("off", _P), ("depth", _P), ("node", _P), ("val", _P), ("K", _I32), ("T", _I32), ("nf", _I32),
                ("mean", _I32), ("threads", _I32), ("scale", ctypes.c_double), ("fused", _I32),
                ("gfeat", _P), ("gthr", _P), ("gval", _P), ("gdepth", _I32),
                ("orig", _P),
                ("node8", _P)]


import platform as _platform

GB_FUSED = int(_platform.machine() in ("arm64", "aarch64"))


NODE = np.dtype([("thr", "<f4"), ("feat", "<i4"), ("left", "<i4"), ("right", "<i4")])
assert NODE.itemsize == 16


def thr_f32(thr: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        f = thr.astype(np.float32)
    lower = np.nextafter(f, np.float32(-np.inf))
    return np.where(f.astype(np.float64) > thr, lower, f).astype(np.float32)


_FN2: list = []


def _fn2() -> Any:
    if not _FN2:
        f = _shlib.lib().shira_sk_walk2
        f.argtypes = [ctypes.POINTER(_SkWalk), _P, _I32, _I64, _I32, _P, _P]
        f.restype = ctypes.c_int
        _FN2.append(f)
    return _FN2[0]


def _threads() -> int:
    t = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(64, int(t)))


def _trees(est: Any) -> list:
    if type(est).__name__ in GB:
        return [t for stage in est.estimators_ for t in stage]
    return list(est.estimators_) if hasattr(est, "estimators_") else [est]


def _perfect(trees: list) -> tuple | None:
    D = max(int(e.tree_.max_depth) for e in trees)
    if D > 4:
        return None
    T = len(trees)
    gf, gt, gv = np.zeros((T, 16), np.uint32), np.full((T, 16), np.inf, np.float64), np.zeros((T, 16))
    for i, e in enumerate(trees):
        t = e.tree_
        cur = {0: 0}
        for lv in range(D):
            nxt = {}
            for j in range(1 << lv):
                pos, nd = (1 << lv) - 1 + j, cur.get(j)
                if nd is None or t.children_left[nd] < 0:
                    gf[i, pos] = np.uint32(1) << np.uint32(31)
                    if nd is not None:
                        nxt[2 * j] = nd
                    continue
                gf[i, pos] = np.uint32(t.feature[nd]) | (np.uint32(bool(t.missing_go_to_left[nd])) << np.uint32(31))
                gt[i, pos] = t.threshold[nd]
                nxt[2 * j], nxt[2 * j + 1] = int(t.children_left[nd]), int(t.children_right[nd])
            cur = nxt
        for j in range(1 << D):
            if j in cur:
                gv[i, j] = float(t.value[cur[j], 0, 0])
    return gf.view(np.int32), thr_f32(gt.ravel()).reshape(T, 16), gv, D


def _sibling_order(t: Any) -> tuple:
    cl, cr = np.asarray(t.children_left, np.int64), np.asarray(t.children_right, np.int64)
    new_of = np.zeros(t.node_count, np.int64)
    parts, nxt, fr = [np.zeros(1, np.int64)], 1, np.zeros(1, np.int64)
    for _ in range(int(t.max_depth) + 1):
        inner = fr[cl[fr] >= 0]
        if inner.size == 0:
            break
        kids = np.empty(2 * inner.size, np.int64)
        kids[0::2], kids[1::2] = cl[inner], cr[inner]
        new_of[kids] = nxt + np.arange(kids.size)
        nxt += kids.size
        parts.append(kids)
        fr = kids
    order = np.concatenate(parts)
    assert order.size == t.node_count and new_of[order[-1]] == t.node_count - 1
    return order, new_of


def _pack(est: Any, kind: str) -> dict | None:
    trees = _trees(est)
    key = (kind, id(getattr(est, "estimators_", est)), len(trees), id(trees[0].tree_))
    hit = est.__dict__.get(KEY)
    if hit is not None and hit.get(kind, {}).get("key") == key:
        return hit[kind]
    feat, thr, left, right, nanl, val, off, depth, orig = [], [], [], [], [], [], [0], [], []
    for e in trees:
        t = e.tree_
        if t.n_outputs != 1 and kind != "reg":
            return None
        if kind == "gb":
            K = int(est.n_trees_per_iteration_)
            v = np.zeros((t.node_count, K))
            v[:, len(feat) % K] = np.asarray(t.value[:, 0, 0], dtype=np.float64)
        elif kind == "reg":
            v = np.asarray(t.value[:, :, 0], dtype=np.float64)
        else:
            v = np.asarray(t.value[:, 0, :], dtype=np.float64)
        if kind == "reg":
            pass
        elif kind == "proba":
            v = v[:, :int(e.n_classes_)]
            if _SK_DIVIDES:
                norm = v.sum(axis=1)[:, np.newaxis]
                norm[norm == 0.0] = 1.0
                v = v / norm
        elif kind == "raw":
            v = v[:, :int(e.n_classes_)]
        f_ = np.asarray(t.feature, dtype=np.int32)
        th_ = np.asarray(t.threshold, dtype=np.float64)
        l_ = np.asarray(t.children_left, dtype=np.int32)
        r_ = np.asarray(t.children_right, dtype=np.int32)
        nl_ = np.asarray(t.missing_go_to_left, dtype=np.int32)
        leaf = f_ < 0
        me = np.arange(t.node_count, dtype=np.int32)
        f_, th_, nl_ = np.where(leaf, 0, f_), np.where(leaf, np.inf, th_), np.where(leaf, 1, nl_)
        order, new_of = _sibling_order(t)
        f_, th_, nl_, v, leaf = f_[order], th_[order], nl_[order], v[order], leaf[order]
        l_ = np.where(leaf, me, new_of[l_[order]]).astype(np.int32)
        r_ = np.where(leaf, me, l_ + 1)
        orig.append(order.astype(np.int32))
        feat.append(f_.astype(np.int32))
        thr.append(th_)
        left.append(l_.astype(np.int32))
        right.append(r_.astype(np.int32))
        nanl.append(nl_.astype(np.int32))
        depth.append(int(t.max_depth))
        val.append(v)
        off.append(off[-1] + t.node_count)
    nodes = np.empty(off[-1], dtype=NODE)
    fe = np.concatenate(feat).astype(np.uint32) | (np.concatenate(nanl).astype(np.uint32) << np.uint32(31))
    nodes["thr"], nodes["feat"] = thr_f32(np.concatenate(thr)), fe.view(np.int32)
    nodes["left"], nodes["right"] = np.concatenate(left), np.concatenate(right)
    pk = {"key": key, "off": np.asarray(off, dtype=np.int64), "nodes": nodes, "depth": np.asarray(depth, dtype=np.int32),
          "val": np.ascontiguousarray(np.concatenate(val)), "K": int(val[0].shape[1]), "T": len(trees),
          "orig": np.ascontiguousarray(np.concatenate(orig))}
    if max(np.diff(pk["off"])) <= (1 << 20) and int(est.n_features_in_) <= 2048:
        fe_u = fe & np.uint32(0x7FFFFFFF)
        meta = (nodes["left"].astype(np.uint32) | (fe_u << np.uint32(20)) | (fe & np.uint32(0x80000000)))
        pk["node8"] = np.ascontiguousarray(nodes["thr"].view(np.uint32).astype(np.uint64) |
                                           (meta.astype(np.uint64) << np.uint64(32)))
    forest = 2 if kind == "gb" else int(hasattr(est, "estimators_"))
    g = _perfect(trees) if kind == "gb" and not GB_FUSED else None
    if g is not None:
        pk["gfeat"], pk["gthr"], pk["gval"] = (np.ascontiguousarray(a) for a in g[:3])
    pk["w"] = _SkWalk(pk["off"].ctypes.data, pk["depth"].ctypes.data, nodes.ctypes.data, pk["val"].ctypes.data, pk["K"], pk["T"],
                      int(est.n_features_in_), forest, _threads(),
                      float(est.learning_rate) if kind == "gb" else 1.0, GB_FUSED if kind == "gb" else 0,
                      pk["gfeat"].ctypes.data if g else None, pk["gthr"].ctypes.data if g else None,
                      pk["gval"].ctypes.data if g else None, int(g[3]) if g else 0, pk["orig"].ctypes.data,
                      pk["node8"].ctypes.data if "node8" in pk else None)
    t0 = trees[0]
    pk["check"] = 2 if (t0.__sklearn_tags__().input_tags.allow_nan and getattr(t0, "monotonic_cst", None) is None) else 1
    est.__dict__.setdefault(KEY, {})[kind] = pk
    return pk


def _walk(est: Any, X: np.ndarray, pk: dict, mean: bool, want_out: bool, want_leaves: bool) -> tuple:
    n, nf = X.shape
    assert X.dtype in (np.float32, np.float64) and X.flags.c_contiguous and nf == pk["w"].nf
    assert not want_out or bool(mean) == bool(pk["w"].mean)
    out = np.empty((n, pk["K"])) if want_out else None
    lv = np.empty((n, pk["T"]), dtype=np.int64) if want_leaves else None
    rc = _fn2()(ctypes.byref(pk["w"]), X.ctypes.data, int(X.dtype == np.float64), n, 0,
                None if out is None else out.ctypes.data, None if lv is None else lv.ctypes.data)
    assert rc == 0, f"shira_sk_walk2 rc {rc}"
    return out, lv


def _rows(est: Any, X: Any, check_input: bool) -> np.ndarray | None:
    from scipy.sparse import issparse

    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(est)
    Xv = est._validate_X_predict(X, check_input) if not hasattr(est, "estimators_") else est._validate_X_predict(X)
    if issparse(Xv) or Xv.ndim != 2 or Xv.shape[0] == 0:
        return None
    return np.ascontiguousarray(Xv)


def _fast(est: Any, X: Any, kind: str, want_out: bool, want_leaves: bool) -> tuple | None:
    if type(X) is not np.ndarray or X.ndim != 2 or X.dtype not in (np.float32, np.float64) or not X.flags.c_contiguous \
            or X.shape[0] < 1 or "feature_names_in_" in est.__dict__ or X.shape[1] != est.__dict__.get("n_features_in_", -1):
        return None
    if "tree_" not in est.__dict__ and "estimators_" not in est.__dict__:
        return None
    pk = _pack(est, kind)
    if pk is None:
        return None
    n = X.shape[0]
    out = np.empty((n, pk["K"])) if want_out else None
    lv = np.empty((n, pk["T"]), dtype=np.int64) if want_leaves else None
    rc = _fn2()(ctypes.byref(pk["w"]), X.ctypes.data, int(X.dtype == np.float64), n, pk["check"],
                None if out is None else out.ctypes.data, None if lv is None else lv.ctypes.data)
    if rc != 0:
        return None
    return out, lv


def _reg_out(est: Any, out: np.ndarray) -> np.ndarray:
    return out[:, 0] if int(getattr(est, "n_outputs_", 1)) == 1 else out


def _getstate_without_cache(base: Any) -> Any:
    def __getstate__(self: Any) -> Any:
        state = base.__getstate__(self)
        if isinstance(state, dict):
            state = dict(state)
            state.pop(KEY, None)
        return state

    return __getstate__


def make_gb(base: Any, record: Any) -> dict:
    name = base.__name__

    def _raw_predict(self: Any, X: Any) -> Any:
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self)
        raw = self._raw_predict_init(X)
        if type(X) is np.ndarray and X.ndim == 2 and X.dtype in (np.float32, np.float64) and X.flags.c_contiguous \
                and X.shape[0] > 0:
            pk = _pack(self, "gb")
            if pk is not None:
                raw = np.ascontiguousarray(raw, dtype=np.float64)
                rc = _fn2()(ctypes.byref(pk["w"]), X.ctypes.data, int(X.dtype == np.float64), X.shape[0], 0,
                            raw.ctypes.data, None)
                if rc == 0:
                    record("shira", name)
                    return raw
        record("sklearn", name, "_raw_predict: rows not a dense float array")
        return base._raw_predict(self, X)

    _raw_predict.__doc__ = base._raw_predict.__doc__
    return {"_raw_predict": _raw_predict, "__getstate__": _getstate_without_cache(base)}


HNODE = np.dtype([("thr", "<f8"), ("feat", "<i4"), ("left", "<i4"), ("right", "<i4"), ("pad", "<i4")])
assert HNODE.itemsize == 24
HGB = {"HistGradientBoostingRegressor", "HistGradientBoostingClassifier"}
_FNH: list = []


def _fnh() -> Any:
    if not _FNH:
        f = _shlib.lib().shira_hgb_walk
        f.argtypes = [_P, _P, _P, _P, _I32, _I32, _P, _I64, _I32, _I32, _P]
        f.restype = ctypes.c_int
        _FNH.append(f)
    return _FNH[0]


def _pack_hgb(est: Any) -> dict | None:
    preds = est._predictors
    key = ("hgb", id(preds), len(preds))
    hit = est.__dict__.get(KEY, {}).get("hgb")
    if hit is not None and hit["key"] == key:
        return hit
    nodes_l, vals, off, depth = [], [], [0], []
    for it in preds:
        for p in it:
            nd = p.nodes
            if bool(np.any(nd["is_categorical"])):
                return None
            leaf = nd["is_leaf"].astype(bool)
            me = np.arange(nd.shape[0], dtype=np.int32)
            h = np.empty(nd.shape[0], dtype=HNODE)
            fe = np.where(leaf, 0, nd["feature_idx"]).astype(np.uint32)
            ml = np.where(leaf, 1, nd["missing_go_to_left"]).astype(np.uint32)
            h["feat"] = (fe | (ml << np.uint32(31))).view(np.int32)
            h["thr"] = np.where(leaf, np.inf, nd["num_threshold"].astype(np.float64))
            h["left"] = np.where(leaf, me, nd["left"]).astype(np.int32)
            h["right"] = np.where(leaf, me, nd["right"]).astype(np.int32)
            h["pad"] = 0
            nodes_l.append(h)
            vals.append(nd["value"].astype(np.float64))
            off.append(off[-1] + nd.shape[0])
            depth.append(int(nd["depth"].max()))
    pk = {"key": key, "nodes": np.concatenate(nodes_l), "val": np.concatenate(vals),
          "off": np.asarray(off, dtype=np.int64), "depth": np.asarray(depth, dtype=np.int32), "T": len(depth),
          "K": int(est.n_trees_per_iteration_)}
    est.__dict__.setdefault(KEY, {})["hgb"] = pk
    return pk


def _tree_leaves(nd: np.ndarray) -> tuple:
    n = nd.shape[0]
    left, right = nd["left"].astype(np.int64), nd["right"].astype(np.int64)
    leaf = left == np.arange(n)
    cnt = np.ones(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        if not leaf[i]:
            cnt[i] = cnt[left[i]] + cnt[right[i]]
    st = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if not leaf[i]:
            st[left[i]], st[right[i]] = st[i], st[i] + cnt[left[i]]
    return leaf, cnt, st


_FND: list = []
QD_MAX_BYTES = 32 << 20


def _fnd() -> Any:
    if not _FND:
        f = _shlib.lib().shira_hgb_qd
        f.argtypes = [_P, _I32, _P, _P, _P, _P, _I32, _I32, _P, _P, _I32, _I32, _P, _I64, _I32, _I32, _P]
        f.restype = ctypes.c_int
        _FND.append(f)
    return _FND[0]


def _pack_hgb_qd(pk: dict) -> dict | None:
    if "qd" in pk:
        return pk["qd"]
    pk["qd"] = None
    nodes, off, T = pk["nodes"], pk["off"], pk["T"]
    recs, lvs, loff, maxl = [], [], [0], 1
    for t in range(T):
        nd = nodes[off[t]:off[t + 1]]
        leaf, cnt, st = _tree_leaves(nd)
        if cnt[0] > 64:
            return None
        maxl = max(maxl, int(cnt[0]))
        lv = np.empty(int(cnt[0]))
        lv[st[leaf]] = pk["val"][off[t]:off[t + 1]][leaf]
        lvs.append(lv)
        loff.append(loff[-1] + lv.shape[0])
        fv = nd["feat"].view(np.uint32)
        for i in np.flatnonzero(~leaf):
            lft = int(nd["left"][i])
            mask = ((1 << 64) - 1) ^ (((1 << int(cnt[lft])) - 1) << int(st[i]))
            recs.append((int(fv[i] & 0x7FFFFFFF), t, float(nd["thr"][i]), int(fv[i] >> 31), mask))
    if not recs:
        return None
    wbits = 32 if maxl <= 32 else 64
    wdt = np.uint32 if wbits == 32 else np.uint64
    Tpad = -(-T // 16) * 16
    feats = sorted({r[0] for r in recs})
    ui = {f: j for j, f in enumerate(feats)}
    cuts = [sorted({r[2] for r in recs if r[0] == f}) for f in feats]
    rows = [len(c) + 2 for c in cuts]
    if sum(rows) * Tpad * (wbits // 8) > QD_MAX_BYTES:
        return None
    doff = np.zeros(len(feats), dtype=np.int64)
    doff[1:] = np.cumsum([r * Tpad for r in rows])[:-1]
    D = np.full(sum(rows) * Tpad, np.iinfo(wdt).max, dtype=wdt)
    cpos = [{c: j for j, c in enumerate(cs)} for cs in cuts]
    full = (1 << wbits) - 1
    for f, t, thr, ml, mask in recs:
        u = ui[f]
        m = len(cuts[u])
        mk = wdt(mask & full)
        blk = D[doff[u]: doff[u] + rows[u] * Tpad].reshape(rows[u], Tpad)
        blk[cpos[u][thr] + 1: m + 1, t] &= mk
        if not ml:
            blk[m + 1, t] &= mk
    coff = np.zeros(len(feats) + 1, dtype=np.int64)
    coff[1:] = np.cumsum([len(c) for c in cuts])
    pk["qd"] = {"D": D, "wbits": wbits, "doff": doff, "cuts": np.asarray([v for c in cuts for v in c] + [0.0]),
                "coff": coff, "used": np.asarray(feats, dtype=np.int32), "Tpad": Tpad, "lv": np.concatenate(lvs),
                "loff": np.asarray(loff[:-1], dtype=np.int64)}
    return pk["qd"]


def make_hgb(base: Any, record: Any) -> dict:
    name = base.__name__

    def _raw_predict(self: Any, X: Any, n_threads: Any = None) -> Any:
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self)
        if getattr(self, "_in_fit", False):
            return base._raw_predict(self, X, n_threads)
        pk = _pack_hgb(self)
        if pk is None:
            record("sklearn", name, "_raw_predict: categorical splits (stock's walk)")
            return base._raw_predict(self, X, n_threads)
        Xp = np.ascontiguousarray(self._preprocess_X(X, reset=False), dtype=np.float64)
        n = Xp.shape[0]
        raw = np.zeros((n, pk["K"]), dtype=self._baseline_prediction.dtype)
        raw += self._baseline_prediction
        dk = _pack_hgb_qd(pk) if os.environ.get("SHIRA_HGB_KERNEL", "qd") == "qd" else None
        if n and dk is not None:
            rc = _fnd()(dk["D"].ctypes.data, dk["wbits"], dk["doff"].ctypes.data, dk["cuts"].ctypes.data,
                        dk["coff"].ctypes.data, dk["used"].ctypes.data, dk["used"].shape[0], dk["Tpad"],
                        dk["lv"].ctypes.data, dk["loff"].ctypes.data, pk["T"], pk["K"], Xp.ctypes.data, n, Xp.shape[1],
                        _threads(), raw.ctypes.data)
            assert rc == 0, f"shira_hgb_qd rc {rc}"
            record("shira", name)
            return raw
        if n:
            rc = _fnh()(pk["nodes"].ctypes.data, pk["off"].ctypes.data, pk["depth"].ctypes.data, pk["val"].ctypes.data,
                        pk["T"], pk["K"], Xp.ctypes.data, n, Xp.shape[1], _threads(), raw.ctypes.data)
            assert rc == 0, f"shira_hgb_walk rc {rc}"
        record("shira", name)
        return raw

    _raw_predict.__doc__ = base._raw_predict.__doc__
    return {"_raw_predict": _raw_predict, "__getstate__": _getstate_without_cache(base)}


def make(base: Any, record: Any) -> dict:
    name = base.__name__
    forest = name.startswith(("RandomForest", "ExtraTrees"))
    clf = name.endswith("Classifier")

    def _fallback(self: Any, method: str, why: str, *args: Any, **kwargs: Any) -> Any:
        record("sklearn", name, f"{method}: {why}")
        return getattr(base, method)(self, *args, **kwargs)

    def predict(self: Any, X: Any, check_input: bool = True) -> Any:
        if clf and forest:
            return base.predict(self, X)
        got = _fast(self, X, "raw" if clf else "reg", True, False)
        if got is not None:
            record("shira", name)
            return self.classes_.take(np.argmax(got[0], axis=1), axis=0) if clf else _reg_out(self, got[0])
        Xv = _rows(self, X, check_input)
        pk = None if Xv is None else _pack(self, "raw" if clf else "reg")
        if pk is None:
            return _fallback(self, "predict", "sparse X or several outputs", X) if forest else \
                _fallback(self, "predict", "sparse X or several outputs", X, check_input)
        out, _ = _walk(self, Xv, pk, forest, True, False)
        record("shira", name)
        if clf:
            return self.classes_.take(np.argmax(out, axis=1), axis=0)
        return _reg_out(self, out)

    def predict_proba(self: Any, X: Any, check_input: bool = True) -> Any:
        got = _fast(self, X, "proba", True, False)
        if got is not None:
            record("shira", name)
            return got[0]
        Xv = _rows(self, X, check_input)
        pk = None if Xv is None else _pack(self, "proba")
        if pk is None:
            return _fallback(self, "predict_proba", "sparse X or several outputs", X) if forest else \
                _fallback(self, "predict_proba", "sparse X or several outputs", X, check_input)
        out, _ = _walk(self, Xv, pk, forest, True, False)
        record("shira", name)
        return out

    def apply(self: Any, X: Any, check_input: bool = True) -> Any:
        got = _fast(self, X, "raw" if clf else "reg", False, True)
        if got is not None:
            record("shira", name)
            return got[1] if forest else got[1][:, 0]
        Xv = _rows(self, X, check_input)
        pk = None if Xv is None else _pack(self, "raw" if clf else "reg")
        if pk is None:
            return _fallback(self, "apply", "sparse X or several outputs", X) if forest else \
                _fallback(self, "apply", "sparse X or several outputs", X, check_input)
        _, lv = _walk(self, Xv, pk, False, False, True)
        record("shira", name)
        return lv if forest else lv[:, 0]

    ns = {"predict": predict, "apply": apply}
    if clf:
        ns["predict_proba"] = predict_proba
    for k, f in ns.items():
        f.__doc__ = getattr(base, k).__doc__
        f.__name__ = k
    ns["__getstate__"] = _getstate_without_cache(base)
    return ns
