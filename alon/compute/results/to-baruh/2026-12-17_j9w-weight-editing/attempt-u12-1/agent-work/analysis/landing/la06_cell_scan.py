"""Cell decomposition of all 67 live units at landings vs one decision after vs rising (K1/K2) vs running on the ground.

For every live unit u and grid cell (r, c): contribution = sum over the 64 channels of 7.weight[u, ch*49 + r*7 + c] *
feature[ch*49 + r*7 + c]. Ground-level rows (feet 69-74 at the landing / take-off surface), not stuck, pooled calls 0-4.
Per cell: mean per set and d' = (mean_A - mean_B) / sqrt((var_A + var_B) / 2) for the contrasts
  LAND-POST1, LAND-K1, LAND-RUN, PRE-K1, PRE-K2, LAND-K2
Also Mario's position: quantiles of Mario's picture column and the implied grid columns.
Per unit: the cells with the largest d' for LAND-POST1 and PRE-K1, and the d' of the 'Mario block' sums
(rows 5-6 x cols 1-4, rows 4-6 x cols 1-4, rows 5-6 x cols 2-3) for every contrast.
Writes out_la06_cell_scan.txt and cellmeans.npz (per unit, per set, 7x7 means).
Usage: python work/analysis/landing/la06_cell_scan.py"""
import numpy as np

from lalib import HERE, CALLS, feats, load_weights, NETS

S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
live = np.load(HERE / "live_units.npy")
w = load_weights(NETS["try3"])
W = w["7.weight"][live].astype(np.float32).reshape(len(live), 64, 7, 7)
st, gl = S["set"], S["level"] == 0
rng = np.random.default_rng(7)
want = {}
for nm in ("LAND", "PRE", "POST1", "POST2", "K1", "K2", "K3", "RUN"):
    idx = np.flatnonzero((st == sid[nm]) & gl)
    if nm == "RUN" and len(idx) > 1200:
        idx = np.sort(rng.choice(idx, 1200, replace=False))
    want[nm] = idx
idx = np.flatnonzero(st == sid["FALL"])
want["FALL"] = np.sort(rng.choice(idx, 1000, replace=False))
allidx = np.unique(np.concatenate(list(want.values())))
pos = {g: i for i, g in enumerate(allidx)}
# gather features
offs = np.cumsum([0] + [len(np.load(HERE / f"cache_{c:03d}.npz")["rows"]) for c in CALLS])
F = np.zeros((len(allidx), 3136), np.float32)
for ci, c in enumerate(CALLS):
    fc = feats(c)
    sel = allidx[(allidx >= offs[ci]) & (allidx < offs[ci + 1])]
    F[[pos[g] for g in sel]] = fc[sel - offs[ci]]
F = F.reshape(-1, 64, 7, 7)
C = np.einsum("ncij,ucij->nuij", F, W, optimize=True)  # (n, U, 7, 7)
print("cell contributions", C.shape)
mcol = S["mcol"]
lines = []
for nm in ("LAND", "PRE", "K1", "RUN"):
    v = mcol[want[nm]]
    v = v[np.isfinite(v)]
    lines.append(f"Mario picture column in {nm}: q05 {np.quantile(v, .05):.1f} q25 {np.quantile(v, .25):.1f} median "
                 f"{np.median(v):.1f} q75 {np.quantile(v, .75):.1f} q95 {np.quantile(v, .95):.1f}  (grid col c covers "
                 f"picture cols 8c..8c+35)")
CON = [("LAND", "POST1"), ("LAND", "K1"), ("LAND", "K2"), ("LAND", "RUN"), ("PRE", "K1"), ("PRE", "K2")]
BLOCKS = {"r5-6 c1-4": (slice(5, 7), slice(1, 5)), "r4-6 c1-4": (slice(4, 7), slice(1, 5)),
          "r5-6 c2-3": (slice(5, 7), slice(2, 4)), "r4-6 c0-5": (slice(4, 7), slice(0, 6)),
          "r6 c1-4": (slice(6, 7), slice(1, 5))}
means = {}


def dprime(a, b):
    return (a.mean(0) - b.mean(0)) / np.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-9)


summary = []
for ui, u in enumerate(live):
    sets = {nm: C[[pos[g] for g in want[nm]], ui] for nm in want}
    means[u] = {nm: v.mean(0) for nm, v in sets.items()}
    rec = {"u": u}
    for a, b in CON:
        dp = dprime(sets[a], sets[b])
        rec[f"cell_{a}-{b}"] = dp
        for bn, (rs, cs) in BLOCKS.items():
            sa = sets[a][:, rs, cs].sum((1, 2))
            sb = sets[b][:, rs, cs].sum((1, 2))
            rec[f"blk_{bn}_{a}-{b}"] = (sa.mean() - sb.mean()) / np.sqrt(0.5 * (sa.var() + sb.var()) + 1e-9)
    summary.append(rec)
lines.append("\nBlock d' per unit (block sums of cell contributions). Columns: LAND-POST1, LAND-K1, LAND-K2, LAND-RUN, "
             "PRE-K1, PRE-K2")
for bn in BLOCKS:
    lines.append(f"\n== block {bn}: units sorted by min(LAND-POST1, LAND-K1) ==")
    ss = sorted(summary, key=lambda r: -min(r[f"blk_{bn}_LAND-POST1"], r[f"blk_{bn}_LAND-K1"]))
    for r in ss[:12]:
        lines.append(f"  u{r['u']:3d} " + " ".join(f"{r[f'blk_{bn}_{a}-{b}']:6.2f}" for a, b in CON))
    lines.append(f"  -- sorted by min(PRE-K1, PRE-K2):")
    ss = sorted(summary, key=lambda r: -min(r[f"blk_{bn}_PRE-K1"], r[f"blk_{bn}_PRE-K2"]))
    for r in ss[:8]:
        lines.append(f"  u{r['u']:3d} " + " ".join(f"{r[f'blk_{bn}_{a}-{b}']:6.2f}" for a, b in CON))
lines.append("\nBest single cells per contrast (unit, cell, d'):")
for a, b in CON:
    best = []
    for r in summary:
        dp = r[f"cell_{a}-{b}"]
        for (i, j) in zip(*np.unravel_index(np.argsort(-dp, axis=None)[:3], dp.shape)):
            best.append((dp[i, j], r["u"], i, j))
    best.sort(reverse=True)
    lines.append(f"  {a}-{b}: " + "; ".join(f"u{u} ({i},{j}) {v:.2f}" for v, u, i, j in best[:12]))
txt = "\n".join(lines)
print(txt)
(HERE / "out_la06_cell_scan.txt").write_text(txt, encoding="utf-8")
np.savez_compressed(HERE / "cellmeans.npz", units=live,
                    **{f"{u}_{nm}": means[u][nm] for u in live for nm in want})
np.savez_compressed(HERE / "cell_dprime.npz", units=live,
                    **{f"{r['u']}_{a}-{b}": r[f"cell_{a}-{b}"] for r in summary for a, b in CON})
