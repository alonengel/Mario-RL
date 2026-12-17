"""Role of 9.bias and of the shared (value-like) component of 9.weight; dead units' distance from activation.
(call 0, offline; the only 'edits' here are knock-outs used as measurements: they are not proposals.)

Usage: python work/analysis/units/u12_bias_shared.py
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
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
H = tr["hidden"].astype(np.float64)
Q = tr["q"].astype(np.float64)
n = len(Q)
G = np.load(HERE / "unit_groups.npz")
units = G["trained"]
qmax = Q.max(1)
g0 = np.argmax(H @ W9.T + b9, 1)
print("argmax agreement of float16-hidden recomputation with recorded greedy:", (g0 == np.argmax(Q, 1)).mean())
stuck = qmax < 5
play = ~stuck

# ---------------- 9.bias ----------------
cb = b9 - b9.mean()
print("\n9.bias:", " ".join(f"{NAMES[a]} {b9[a]:+.3f}" for a in range(12)))
print("centred:", " ".join(f"{NAMES[a]} {cb[a]:+.3f}" for a in range(12)))
q_nob = H @ W9.T + b9.mean()
g1 = np.argmax(q_nob, 1)
print(f"knock-out (all 12 biases set to their mean): greedy changes in {np.mean(g1 != g0):.1%} of all decisions; "
      f"stuck {np.mean(g1[stuck] != g0[stuck]):.1%}, playing {np.mean(g1[play] != g0[play]):.1%}")
for a in range(12):
    pass
ch = np.flatnonzero(g1 != g0)
if len(ch):
    pairs = {}
    for i in ch:
        pairs[(g0[i], g1[i])] = pairs.get((g0[i], g1[i]), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
    print("   most common changes (old -> new):", ", ".join(f"{NAMES[a]}->{NAMES[b]} {c}" for (a, b), c in top))

# ---------------- shared component ----------------
m = W9.mean(0)                       # shared (value-like) weight per unit
Wc = W9 - m[None, :]
print("\nShared component: mean over actions of each unit's 9.weight column.")
print(f"  over the 67 active units: mean of shared {m[units].mean():+.3f}, |shared| / |centred| median "
      f"{np.median(np.abs(m[units]) / np.linalg.norm(Wc[:, units], axis=0) * np.sqrt(12)):.2f}")
U_, S_, Vt = np.linalg.svd(W9[:, units], full_matrices=False)
print("  singular values of 9.weight (active columns):", np.round(S_, 2), " share of the first:", round(S_[0] ** 2 / (S_ ** 2).sum(), 3))
print("  first left singular vector (per action):", np.round(U_[:, 0], 3), "(all same sign = shared value direction)")
R = np.corrcoef(W9[:, units])
print(f"  correlation between action rows of 9.weight (active columns): min {R[np.triu_indices(12, 1)].min():.3f}, "
      f"median {np.median(R[np.triu_indices(12, 1)]):.3f}")
# value-like part of Q
V = H @ m + b9.mean()
A = Q - Q.mean(1, keepdims=True)
print(f"  Q mean over actions (value part): playing median {np.median(V[play]):.1f}, stuck median {np.median(V[stuck]):.2f}; "
      f"centred-Q RMS: playing median {np.median(np.sqrt((A[play] ** 2).mean(1))):.2f}, stuck median {np.median(np.sqrt((A[stuck] ** 2).mean(1))):.3f}")
# centred (advantage) structure: SVD of the centred weights over active units, weighted by typical activation
Ac = Wc[:, units] * H[:, units].std(0)[None, :]
Ua, Sa, Va = np.linalg.svd(Ac, full_matrices=False)
print("  centred 9.weight x activation std: singular values", np.round(Sa[:6], 2), "shares", np.round(Sa[:6] ** 2 / (Sa ** 2).sum(), 3))
for k in range(3):
    print(f"   advantage direction {k}: " + " ".join(f"{NAMES[a]} {Ua[a, k]:+.2f}" for a in range(12)) +
          " | top units " + ", ".join(f"{units[t]} {Va[k, t]:+.2f}" for t in np.argsort(-np.abs(Va[k]))[:6]))

# ---------------- what part of the action differences is constant (bias-like) ----------------
# per action: centred Q decomposed into (a) centred bias, (b) always-on units 148+446, (c) the rest, means by mode
for name, msk in (("playing", play), ("stuck", stuck)):
    pb = cb
    p148 = (H[msk][:, [148, 446]] @ Wc[:, [148, 446]].T).mean(0)
    others = [u for u in units if u not in (148, 446)]
    pr = (H[msk][:, others] @ Wc[:, others].T).mean(0)
    print(f"\nmean centred Q in {name} rows = centred bias + units 148/446 + other units:")
    for a in range(12):
        print(f"   {NAMES[a]:6s} {pb[a] + p148[a] + pr[a]:+7.3f} = {pb[a]:+.3f} {p148[a]:+7.3f} {pr[a]:+7.3f}")

# ---------------- dead units: how far from activation ----------------
C = np.load(HERE / "cache_000.npz")
pre = C["pre"]
dead = np.setdiff1d(np.arange(512), units)
mx = pre[:, dead].max(0)
print(f"\nDead units ({len(dead)}): max pre-activation over the 13053 valid rows: median {np.median(mx):+.2f}, "
      f"min {mx.min():+.2f}, max {mx.max():+.2f}; fraction with max > -1: {(mx > -1).mean():.2f}")
print("  their 7.bias: median", np.round(np.median(b7[dead]), 4), " their 9.weight columns: |w| max", np.round(np.abs(W9[:, dead]).max(), 3),
      " centred column L2 median", np.round(np.median(np.linalg.norm(Wc[:, dead], axis=0)), 3))
print("  pre-activation std over rows (how much they vary): median", np.round(np.median(pre[:, dead].std(0)), 3),
      " vs active units median", np.round(np.median(pre[:, units].std(0)), 2))
srt = dead[np.argsort(-mx)][:10]
print("  closest to activation:", ", ".join(f"{u} ({pre[:, u].max():+.2f})" for u in srt))
