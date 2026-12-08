from __future__ import annotations

import os
from typing import Any

import numpy as np

MAX_INDICATORS = 1024
WIDE_VALUES = 300
PASSIVE = frozenset(("verbose", "logging_level", "plot", "plot_file", "silent", "verbose_eval", "metric_period",
                     "log_cout", "log_cerr", "save_snapshot", "snapshot_file", "snapshot_interval", "column_description"))


def _cat_columns(model: Any, kw: dict, names: list) -> list | None:
    cat = kw.get("cat_features")
    if cat is None:
        cat = model._init_params.get("cat_features")
    if cat is None or len(cat) == 0:
        return None
    out = []
    for c in cat:
        j = names.index(c) if isinstance(c, str) and c in names else c
        if not isinstance(j, (int, np.integer)) or not 0 <= int(j) < len(names):
            return None
        out.append(int(j))
    return sorted(set(out))


def _why_not(model: Any, X: Any, y: Any, kw: dict) -> tuple[Any, list | None]:
    import pandas as pd

    if os.environ.get("SHIRA_CAT_ONEHOT", "1") == "0" or y is None:
        return None, None
    if any(k not in PASSIVE and k not in ("cat_features", "sample_weight") and v is not None for k, v in kw.items()):
        return None, None
    if isinstance(X, pd.DataFrame):
        df = X
    elif isinstance(X, np.ndarray) and X.ndim == 2:
        df = pd.DataFrame(X)
    else:
        return None, None
    names = [str(c) for c in df.columns]
    cat = _cat_columns(model, kw, list(df.columns) if all(isinstance(c, str) for c in df.columns) else names)
    if cat is None or len(cat) == df.shape[1] and df.shape[1] == 0:
        return None, None
    p = model._init_params
    if p.get("grow_policy") not in (None, "SymmetricTree") or p.get("task_type", "CPU") != "CPU":
        return None, None
    for key in ("text_features", "embedding_features", "ignored_features", "monotone_constraints", "per_float_feature_quantization"):
        if p.get(key) is not None:
            return None, None
    return df, cat


def fit(model: Any, X: Any, y: Any, kw: dict) -> str | None:
    from shira_cpp import cat_cpp

    from . import _cat_first_read as cfr
    from . import catboost as scb
    from . import export_cat

    if not cfr.mode_on():
        return None
    df, cat = _why_not(model, X, y, kw)
    if df is None or cat is None:
        return None
    stock_limit = int(model._init_params.get("one_hot_max_size", 2))
    wide = os.environ.get("SHIRA_CAT_ONEHOT_VALUES", "")
    limit = max(stock_limit, int(wide) if wide.isdigit() else WIDE_VALUES)
    n, F = int(df.shape[0]), int(df.shape[1])
    num = [j for j in range(F) if j not in cat]
    texts, codes = [], []
    for j in cat:
        col = df.iloc[:, j]
        if bool(col.isna().any()):
            return None
        import pandas as pd

        code, uniq = pd.factorize(col.astype(str), sort=True)
        if len(uniq) > limit or len(uniq) < 2:
            return None
        texts.append([str(u) for u in uniq])
        codes.append(code.astype(np.int64))
    width = sum(len(t) for t in texts)
    if width > MAX_INDICATORS:
        return None
    try:
        Xn = np.ascontiguousarray(df.iloc[:, num].to_numpy(dtype=np.float32)) if num else np.empty((n, 0), dtype=np.float32)
    except (TypeError, ValueError):
        return None
    Xe = np.zeros((n, len(num) + width), dtype=np.float32)
    Xe[:, :len(num)] = Xn
    owner, at = [], len(num)
    for ci, code in enumerate(codes):
        Xe[np.arange(n), at + code] = 1.0
        owner += [(ci, v) for v in range(len(texts[ci]))]
        at += len(texts[ci])
    inner_params = {k: v for k, v in model._init_params.items() if k not in ("one_hot_max_size", "cat_features")}
    inner = type(model)(**inner_params)
    inner_kw = {k: v for k, v in kw.items() if k != "cat_features"}
    held = os.environ.get("SHIRA_CAT_FIRST_READ_SHAPES_ENGINE")
    os.environ["SHIRA_CAT_FIRST_READ_SHAPES_ENGINE"] = "1"
    seen = len(cfr.log)
    last = cfr.log[-1] if cfr.log else None
    try:
        inner.fit(Xe, y, **inner_kw)
    finally:
        if held is None:
            os.environ.pop("SHIRA_CAT_FIRST_READ_SHAPES_ENGINE", None)
        else:
            os.environ["SHIRA_CAT_FIRST_READ_SHAPES_ENGINE"] = held
    if scb.last_backend != "shira" or not cfr._symmetric(inner):
        return None
    fresh = bool(cfr.log) and (len(cfr.log) > seen or cfr.log[-1] is not last)
    if not fresh or cfr.log[-1].get("grower") != "shira":
        return None
    doc = cfr._json_doc(inner, fresh=True)
    ff = doc["features_info"]["float_features"]
    assert len(ff) == Xe.shape[1] and "oblivious_trees" in doc
    names = [str(c) for c in df.columns]
    used: list = [set() for _ in cat]
    for tree in doc["oblivious_trees"]:
        for s in tree["splits"] or []:
            f = int(s["float_feature_index"])
            if f >= len(num):
                ci, v = owner[f - len(num)]
                used[ci].add(v)
    hashes = [[int(np.uint32(cat_cpp.cat_hash(t)).astype(np.int32)) for t in tx] for tx in texts]
    order = [sorted(u, key=lambda v, ci=ci: hashes[ci][v]) for ci, u in enumerate(used)]
    floats, foff, run = [], [], 0
    for k, j in enumerate(num):
        e = dict(ff[k])
        e.update({"feature_index": k, "flat_feature_index": j, "feature_id": names[j]})
        floats.append(e)
        foff.append(run)
        run += len(e.get("borders") or [])
    coff, cats = [], []
    for ci, j in enumerate(cat):
        coff.append(run)
        run += len(order[ci])
        cats.append({"feature_id": names[j], "feature_index": ci, "flat_feature_index": j,
                     "values": [hashes[ci][v] for v in order[ci]]})
    trees = []
    for tree in doc["oblivious_trees"]:
        splits = []
        for s in tree["splits"] or []:
            f = int(s["float_feature_index"])
            if f < len(num):
                b = np.asarray(floats[f].get("borders") or [], dtype=np.float32)
                i = int(np.searchsorted(b, np.float32(s["border"])))
                assert i < b.size and b[i] == np.float32(s["border"])
                splits.append({"border": float(np.float32(s["border"])), "float_feature_index": f,
                               "split_index": foff[f] + i, "split_type": "FloatFeature"})
            else:
                ci, v = owner[f - len(num)]
                splits.append({"cat_feature_index": ci, "split_index": coff[ci] + order[ci].index(v),
                               "split_type": "OneHotFeature", "value": hashes[ci][v]})
        trees.append({"leaf_values": tree["leaf_values"], "leaf_weights": tree.get("leaf_weights", []), "splits": splits})
    out = {"features_info": {"float_features": floats, "categorical_features": cats}, "oblivious_trees": trees,
           "scale_and_bias": doc.get("scale_and_bias", [1, [0]])}
    cp = (doc.get("model_info") or {}).get("class_params")
    if cp is not None:
        out["model_info"] = {"class_params": cp}
    flat = np.asarray(inner.get_leaf_values(), dtype=np.float64)
    scale, bias = inner.get_scale_and_bias()
    rate = float(inner.learning_rate_)
    seed = int(getattr(inner, "_random_seed", 0) or 0)
    export_cat.load_doc(model, out)
    model.set_leaf_values(flat)
    model.set_scale_and_bias(scale, bias)
    scb._stamp(model, {"seed": seed, "learning_rate": rate})
    keep = dict(model._init_params)
    try:
        if keep.get("learning_rate") is None:
            model._init_params["learning_rate"] = rate
        m = min(n, 2000)
        rec = scb._nofit_param_record(model, (df.iloc[:m], np.asarray(y)[:m], {"cat_features": list(cat)}))
    finally:
        model._init_params = keep
    meta = model.get_metadata()
    for key, text in rec.items():
        meta[key] = text
    assert int(model.tree_count_) == int(inner.tree_count_) and np.array_equal(np.asarray(model.get_leaf_values()), flat)
    over = sum(1 for t in texts if len(t) > stock_limit)
    note = (f"; {over} of them {'has' if over == 1 else 'have'} more values than one_hot_max_size = {stock_limit}: stock "
            f"would build target statistics there, SHIRA's default takes one-hot splits up to {limit} values (not stock's trees; "
            f"SHIRA_CAT_ONEHOT_VALUES=0 keeps stock's rule)") if over else ""
    return (f"fitted through indicator columns (SHIRA's default for categorical columns of few values): {len(cat)} categorical "
            f"column{'s' if len(cat) > 1 else ''} with {width} values in all (each at most {limit}){note} as "
            f"indicator columns beside {len(num)} float columns, the numeric call fitted by SHIRA "
            f"({int(model.tree_count_)} trees), its indicator splits written as CatBoost one-hot splits on the "
            f"categorical columns; SHIRA_CAT_ONEHOT=0 turns it off")
