"""Overview of Linear 7 / Linear 9: weight norms vs. initialisation, activation statistics, dead units,
and how much of the action differences each group of units produces (call 0, offline).

Usage: python work/analysis/units/u01_overview.py
Writes work/analysis/units/unit_groups.npz (trained / near-init / dead unit lists, per-unit stats).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

np.set_printoptions(precision=3, suppress=True, linewidth=200)
res, tr = load_call(0)
w = base()
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
H = tr["hidden"].astype(np.float32)          # (13143, 512) recorded, post-ReLU
Q = tr["q"].astype(np.float32)
n = len(H)

# ---------------- weight norms vs PyTorch default init ----------------
init7 = 1 / np.sqrt(3136)     # U(-a, a): std a/sqrt(3)
init9 = 1 / np.sqrt(512)
print(f"init: 7.weight U(+-{init7:.4f}) -> row L2 expected {np.sqrt(3136) * init7 / np.sqrt(3):.3f};"
      f" 9.weight U(+-{init9:.4f}) -> column L2 expected {np.sqrt(12) * init9 / np.sqrt(3):.3f}")
r7 = np.linalg.norm(W7, axis=1)
c9 = np.linalg.norm(W9, axis=0)
W9c = W9 - W9.mean(0, keepdims=True)
c9c = np.linalg.norm(W9c, axis=0)
print("7.weight row L2 histogram:", np.histogram(r7, bins=[0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1, 1.5, 2, 3, 4, 6, 10])[0],
      "edges 0,.5,.55,.6,.65,.7,.8,1,1.5,2,3,4,6,10")
print("9.weight column L2 histogram:", np.histogram(c9, bins=[0, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.5, 1, 2, 5])[0],
      "edges 0,.05,.08,.1,.12,.15,.2,.3,.5,1,2,5")
trained = np.flatnonzero(r7 > 2)
mid = np.flatnonzero((r7 > 0.8) & (r7 <= 2))
nearinit = np.flatnonzero(r7 <= 0.8)
print(f"units with row L2 > 2: {len(trained)}; 0.8-2: {len(mid)}; <= 0.8: {len(nearinit)}")
print("row L2 of the 'mid' units:", np.round(np.sort(r7[mid]), 2))
print("min row L2 among trained:", r7[trained].min().round(3), " max among the rest:", r7[r7 <= 2].max().round(3))
print("7.bias: trained mean", b7[trained].mean().round(3), "range", b7[trained].min().round(3), b7[trained].max().round(3),
      "| near-init mean", b7[nearinit].mean().round(4), "std", b7[nearinit].std().round(4))
print("9.weight column L2: trained median", np.median(c9[trained]).round(3), "near-init median", np.median(c9[nearinit]).round(3),
      "near-init 95th pct", np.percentile(c9[nearinit], 95).round(3))
print("9.weight centred column L2: trained median", np.median(c9c[trained]).round(3),
      "near-init median", np.median(c9c[nearinit]).round(3))
# W7 rows of near-init units: are they moved at all from init? compare with uniform distribution moments
v = W7[nearinit].ravel()
print(f"near-init 7.weight entries: std {v.std():.5f} (init {init7/np.sqrt(3):.5f}), max |w| {np.abs(v).max():.4f}"
      f" (init bound {init7:.4f}), fraction beyond bound {(np.abs(v) > init7).mean():.4f}")
v9 = W9[:, nearinit].ravel()
print(f"near-init 9.weight entries: std {v9.std():.4f} (init {init9/np.sqrt(3):.4f}), fraction beyond bound {(np.abs(v9) > init9).mean():.3f}")

# ---------------- activation statistics ----------------
act_frac = (H > 0).mean(0)
mean_act = H.mean(0)
max_act = H.max(0)
dead = np.flatnonzero(max_act == 0)
rare = np.flatnonzero((max_act > 0) & (act_frac < 0.001))
print(f"\nnever active in 13143 rows: {len(dead)} units ({np.isin(dead, trained).sum()} trained, {np.isin(dead, nearinit).sum()} near-init)")
print(f"active in < 0.1% of rows (but not never): {len(rare)}")
for name, g in (("trained", trained), ("mid", mid), ("near-init", nearinit)):
    print(f"{name:9s}: active-fraction median {np.median(act_frac[g]):.3f}  mean act median {np.median(mean_act[g]):.3f}"
          f"  max act median {np.median(max_act[g]):.2f}  frac of units active >50% rows {(act_frac[g] > 0.5).mean():.2f}")
print("dead trained units:", dead[np.isin(dead, trained)])

# ---------------- contribution to action differences ----------------
# centred contribution of unit h to Q[a]: H[:, h] * W9c[a, h]; its spread over actions per row
spread = np.zeros(512)
gapc = np.zeros(512)
order = np.argsort(-Q, axis=1, kind="stable")
a1, a2 = order[:, 0], order[:, 1]
for h in range(512):
    c = H[:, h:h + 1] * W9c[:, h][None, :]          # (n, 12)
    spread[h] = np.sqrt((c ** 2).mean(1)).mean()   # RMS over actions, mean over rows
    gapc[h] = np.abs(c[np.arange(n), a1] - c[np.arange(n), a2]).mean()
tot = spread.sum()
for name, g in (("trained", trained), ("mid", mid), ("near-init", nearinit)):
    print(f"{name:9s}: share of summed per-unit action spread {spread[g].sum() / tot:.3f};"
          f" share of summed |contribution to top1-top2 gap| {gapc[g].sum() / gapc.sum():.3f}")
# group-level: the centred Q produced by each group, its RMS over actions
for name, g in (("trained", trained), ("mid", mid), ("near-init", nearinit)):
    cq = H[:, g] @ W9c[:, g].T
    print(f"{name:9s}: group centred-Q RMS over actions (mean over rows) {np.sqrt((cq ** 2).mean(1)).mean():.3f};"
          f" mean |group part of top1-top2 gap| {np.abs(cq[np.arange(n), a1] - cq[np.arange(n), a2]).mean():.3f}")
qc_total = Q - Q.mean(1, keepdims=True)
print("total centred-Q RMS over actions (mean over rows):", np.sqrt((qc_total ** 2).mean(1)).mean().round(3),
      " mean top1-top2 gap:", (Q[np.arange(n), a1] - Q[np.arange(n), a2]).mean().round(3))
cb = b9 - b9.mean()
print("centred 9.bias RMS:", np.sqrt((cb ** 2).mean()).round(3))

top = np.argsort(-spread)[:40]
print("\n40 units with the largest mean action spread: unit(rowL2, spread)")
print(" ".join(f"{u}({r7[u]:.1f},{spread[u]:.3f})" for u in top))
print("near-init units with the largest spread:", " ".join(f"{u}({r7[u]:.2f},{spread[u]:.3f},act{act_frac[u]:.2f})"
                                                       for u in nearinit[np.argsort(-spread[nearinit])[:15]]))

np.savez(HERE / "unit_groups.npz", trained=trained, mid=mid, nearinit=nearinit, dead=dead, rare=rare, r7=r7, c9=c9,
         c9c=c9c, act_frac=act_frac, mean_act=mean_act, max_act=max_act, spread=spread, gapc=gapc)
print("wrote unit_groups.npz")
