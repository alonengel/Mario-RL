"""Diagnostic: is a landing / falling signal present at all in the 3136 conv features (the input of Linear 7)?
If no single feature separates the sets, no restricted copy of a Linear-7 row can (it is a weighted sum of them) unless
many weak features add up; the per-unit and per-cell scans (la05, la06) cover the trained weightings.
AUC per feature (ground level, not stuck, pooled calls 0-4) for LAND vs POST1, LAND vs RUN, PRE vs K1, PRE vs (K1+K2+K3),
(PRE+LAND) vs (K1+K2+K3+POST1+RUN). Also the paired LAND-POST1 sign consistency per feature (share of events where
the feature is larger at the landing than one decision later).
Usage: python work/analysis/landing/la08_feature_auc.py"""
import numpy as np

from lalib import HERE, CALLS, feats

S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
offs = np.cumsum([0] + [len(np.load(HERE / f"cache_{c:03d}.npz")["rows"]) for c in CALLS])
st, gl = S["set"], S["level"] == 0
nonstuck = ~S["stuck"].astype(bool)
rng = np.random.default_rng(3)
idx = {}
for nm in ("LAND", "PRE", "POST1", "K1", "K2", "K3", "RUN"):
    ii = np.flatnonzero((st == sid[nm]) & gl & nonstuck)
    if len(ii) > 1500:
        ii = np.sort(rng.choice(ii, 1500, replace=False))
    idx[nm] = ii
allidx = np.unique(np.concatenate(list(idx.values())))
pos = {g: i for i, g in enumerate(allidx)}
F = np.zeros((len(allidx), 3136), np.float32)
for ci, c in enumerate(CALLS):
    fc = feats(c)
    m = (allidx >= offs[ci]) & (allidx < offs[ci + 1])
    F[m] = fc[allidx[m] - offs[ci]]


def auc_cols(A, B):
    """AUC per column: P(a > b) + 0.5 P(a == b), via ranks of the pooled values."""
    X = np.concatenate([A, B]).astype(np.float64)
    n1 = len(A)
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        x = X[:, j]
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        r[order] = np.arange(1, len(x) + 1)
        xs = x[order]
        # ties: average ranks
        b = np.flatnonzero(np.diff(xs) != 0)
        starts = np.concatenate([[0], b + 1])
        ends = np.concatenate([b + 1, [len(x)]])
        for s0, e0 in zip(starts, ends):
            if e0 - s0 > 1:
                r[order[s0:e0]] = (s0 + 1 + e0) / 2
        out[j] = (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(x) - n1))
    return out


def G(nms):
    return F[[pos[g] for g in np.concatenate([idx[n] for n in nms])]]


lines = []
for name, a, b in (("LAND vs POST1", ["LAND"], ["POST1"]), ("LAND vs RUN", ["LAND"], ["RUN"]),
                   ("PRE vs K1", ["PRE"], ["K1"]), ("PRE vs K1+K2+K3", ["PRE"], ["K1", "K2", "K3"]),
                   ("PRE+LAND vs K1+K2+K3+POST1+RUN", ["PRE", "LAND"], ["K1", "K2", "K3", "POST1", "RUN"])):
    au = auc_cols(G(a), G(b))
    sep = np.maximum(au, 1 - au)
    top = np.argsort(-sep)[:10]
    lines.append(f"{name}: best features (feature = c*49 + row*7 + col; AUC): " +
                 "; ".join(f"c{j // 49}({(j % 49) // 7},{j % 7}) {au[j]:.3f}" for j in top))
    lines.append(f"   features with max(AUC, 1-AUC) >= 0.80: {(sep >= 0.8).sum()}, >= 0.70: {(sep >= 0.7).sum()}")
txt = "\n".join(lines)
print(txt)
(HERE / "out_la08_feature_auc.txt").write_text(txt, encoding="utf-8")
