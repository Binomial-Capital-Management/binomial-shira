from __future__ import annotations

import os
import re
from types import SimpleNamespace

import numpy as np

from . import _machine
from shira_cpp import product_cpp as pc

MIN_GAIN, MIN_ROWS = 0.005, 2000


def _switch(name: str, features: int) -> int:
    env = os.environ.get("SHIRA_" + name.upper(), "").strip()
    v = int(env) if env.isdigit() else int(_machine.value(name, features))
    assert v >= 0, f"{name} {v}"
    return v


def front(plan: SimpleNamespace, x32: np.ndarray, threads: int) -> SimpleNamespace | None:
    tr, cfg = plan.tr, plan.rs.cfg
    n, F = int(tr.x.shape[0]), int(tr.x.shape[1])
    R = min(_switch("lgb_linear_planes", F), pc.PLANE_MAX_REGIONS)
    if R == 0 or cfg.get("objective") != "regression" or tr.g is not None or bool(tr.cat):
        return None
    assert x32.shape == (n, F) and x32.dtype == np.float32 and threads >= 1
    feats = pc.plane_feats(x32, threads)
    if feats.size == 0 or feats.size > pc.PLANE_MAX_FEATS:
        return None
    y = np.ascontiguousarray(tr.y, dtype=np.float32)
    w = None if tr.w is None else np.ascontiguousarray(tr.w, dtype=np.float32)
    lam = float(cfg.get("linear_lambda", "0"))
    m = max(1, _switch("lgb_linear_planes_sample", F))
    got = pc.plane_regions(x32, y, feats, step=max(1, n // m), max_regions=R, min_gain=MIN_GAIN, min_rows=MIN_ROWS,
                           linear_lambda=lam, weight=w, nthread=threads)
    if got is None:
        return None
    nodes, thr = got
    fit = pc.plane_fit(x32, y, feats, nodes, thr, linear_lambda=lam, weight=w, nthread=threads, rest=True)
    if fit is None:
        return None
    coef, mean, rows, rest = fit
    pl = SimpleNamespace(nodes=nodes, thr=thr, coef=coef, mean=mean, rows=rows, feats=[int(f) for f in feats])
    pl.plan = SimpleNamespace(**{**vars(plan), "tr": SimpleNamespace(**{**vars(tr), "y": rest})})
    pl.line = (f"; region planes first: {coef.shape[0]} region{'s' if coef.shape[0] > 1 else ''} (split on features "
               f"{sorted({int(nd[0]) for nd in nodes})}, found on {len(range(0, n, max(1, n // m)))} rows), a plane on "
               f"{feats.size} features per region solved on all {n} rows, the trees fitted on what they leave "
               f"(lgb_linear_planes)")
    return pl


def _block(pl: SimpleNamespace) -> str:
    nodes = [[int(nd[0]), float(t), int(nd[1]), int(nd[2])] for nd, t in zip(pl.nodes, pl.thr)]
    coef, mean, cnt = list(pl.coef), list(pl.mean), [int(c) for c in pl.rows]
    if not nodes:
        nodes = [[pl.feats[0], 0.0, ~0, ~1]]
        coef, mean, cnt = [coef[0], coef[0]], [mean[0], mean[0]], [cnt[0] // 2, cnt[0] - cnt[0] // 2]
    j = " ".join
    r = lambda v: repr(float(v))
    fs = j(str(f) for f in pl.feats)
    lines = [f"num_leaves={len(coef)}", "num_cat=0", "split_feature=" + j(str(nd[0]) for nd in nodes),
             "split_gain=" + j("1" for _ in nodes), "threshold=" + j(r(nd[1]) for nd in nodes),
             "decision_type=" + j("2" for _ in nodes), "left_child=" + j(str(nd[2]) for nd in nodes),
             "right_child=" + j(str(nd[3]) for nd in nodes), "leaf_value=" + j(r(v) for v in mean),
             "leaf_weight=" + j(str(c) for c in cnt), "leaf_count=" + j(str(c) for c in cnt),
             "internal_value=" + j("0" for _ in nodes), "internal_weight=" + j("0" for _ in nodes),
             "internal_count=" + j("0" for _ in nodes), "is_linear=1",
             "leaf_const=" + j(r(c[-1]) for c in coef), "num_features=" + j(str(len(pl.feats)) for _ in coef),
             "leaf_features=" + "".join(fs + "  " for _ in coef),
             "leaf_coeff=" + "".join(j(r(v) for v in c[:-1]) + "  " for c in coef), "shrinkage=1"]
    return "\n".join(lines) + "\n\n\n"


def splice(text: str, pl: SimpleNamespace) -> str:
    i0, e = text.index("\nTree=0\n") + 1, text.index("end of trees")
    starts = [i0 + mt.start() for mt in re.finditer(r"(?m)^Tree=\d+\n", text[i0:e])] + [e]
    blocks = [text[a:b].split("\n", 1)[1] for a, b in zip(starts[:-1], starts[1:])]
    trees = ["Tree=%d\n%s" % (i, b) for i, b in enumerate([_block(pl)] + blocks)]
    head = re.sub(r"tree_sizes=[^\n]*", "tree_sizes=" + " ".join(str(len(t.encode())) for t in trees), text[:i0])
    assert len(trees) == len(blocks) + 1
    return head + "".join(trees) + text[e:]
