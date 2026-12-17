"""Targeted checks of unit hypotheses on the recorded baseline trace (analysis only, no edits evaluated)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace, load_weights  # noqa: E402

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W9, b9 = w["9.weight"], w["9.bias"]
C9 = W9 - W9.mean(0, keepdims=True)  # centered columns
h = t["hidden"].astype(np.float32)
q = t["q"].astype(np.float32)
qmax = q.max(1)
ep = t["episode"].astype(int)
x = t["x_before"].astype(int)
act = t["action"].astype(int)
rnd = t["random"].astype(bool)
n = len(ep)
low, high = qmax <= 5, qmax > 50
pos = np.zeros(n, int)
for e in np.unique(ep):
    rr = np.flatnonzero(ep == e)
    pos[rr] = np.arange(len(rr))

print("== 1. Unit 122 (and jump-ish units) in the last 10 decisions of the first-Goomba deaths")
U = [122, 399, 448, 258, 70, 447, 432]
for e in (0, 7, 8, 11, 16, 27, 29):
    rr = np.flatnonzero(ep == e)[-10:]
    print(f" ep {e} (max_x {res['episodes'][e]['max_x']}):  pos:x:act:Qmax  | h " + " ".join(str(u) for u in U))
    for r in rr:
        print(f"   {pos[r]:3d}:{x[r]:4d}:{NAMES[act[r]]:5s}{'*' if rnd[r] else ' '}:{qmax[r]:6.1f} | " + " ".join(f"{h[r, u]:5.1f}" for u in U))
# 122 activity around the first Goomba (x 260-300) in episodes that passed it vs died there
died = {0, 7, 8, 11, 16, 27, 29}
m = (x >= 260) & (x <= 305)
for name, s in (("died at Goomba", np.isin(ep, list(died))), ("passed", ~np.isin(ep, list(died)))):
    mm = m & s
    a = h[mm, 122] > 0
    print(f" x 260-305, {name}: rows {mm.sum()}, 122 active {a.mean():.2f}, mean act|active {h[mm, 122][a].mean() if a.any() else 0:.1f}, "
          f"episodes with 122 active {len(np.unique(ep[mm][a]))}/{len(np.unique(ep[mm]))}")

print("\n== 2. Unit 17 at the level start: noop decisions and what 17 contributes")
s = (h[:, 17] > 0) & ~rnd
print(f" policy rows with 17 active: {s.sum()}, chosen actions: " +
      str({NAMES[k]: int(v) for k, v in enumerate(np.bincount(act[s], minlength=12)) if v}))
c17 = h[s, 17][:, None] * C9[:, 17][None, :]
print(" mean centered contribution of 17 on those rows: " + " ".join(f"{NAMES[k]}:{c17[:, k].mean():+.2f}" for k in range(12)))
qm = q[s] - h[s, 17][:, None] * W9[:, 17][None, :]
print(f" margin Q[noop]-Q[R+B] on noop rows: median {np.median((q[s, 0] - q[s, 3])[act[s] == 0]):.2f}; without 17: "
      f"{np.median((qm[:, 0] - qm[:, 3])[act[s] == 0]):.2f}")
noop_eps = np.unique(ep[s & (act == 0)])
print(" episodes with noop while 17 active:", {int(e): int(((ep == e) & s & (act == 0)).sum()) for e in noop_eps})

print("\n== 3. Unit 382 in non-loop stalls (pipe 2 approach) - where/when and output")
s = (h[:, 382] > 0)
for e in np.unique(ep[s]):
    rr = np.flatnonzero((ep == e) & s)
    if len(rr) >= 15:
        print(f" ep {e:2d}: {len(rr)} active rows, x {x[rr].min()}-{x[rr].max()}, pos {pos[rr].min()}-{pos[rr].max()}, "
              f"Qmax med {np.median(qmax[rr]):.1f}, mean act {h[rr, 382].mean():.1f}, actions " +
              str({NAMES[k]: int(v) for k, v in enumerate(np.bincount(act[rr], minlength=12)) if v >= 3}))
pol = s & ~rnd
qm = q[pol] - h[pol, 382][:, None] * W9[:, 382][None, :]
a0, a1 = q[pol].argmax(1), qm.argmax(1)
L = np.array([a in (6, 7, 8, 9) for a in range(12)])
print(f" rows where 382 turns a non-left choice into a left choice: {int((~L[a1] & L[a0]).sum())} of {pol.sum()} active policy rows; "
      f"left->right never? {int((L[a1] & ~L[a0]).sum())}")

print("\n== 4. Unit 447 in HIGH rows: decisive flips and their x")
s = (h[:, 447] > 0) & ~rnd & high
qm = q[s] - h[s, 447][:, None] * W9[:, 447][None, :]
a0, a1 = q[s].argmax(1), qm.argmax(1)
flip = a0 != a1
print(f" HIGH policy rows with 447 active: {s.sum()}, flips: {flip.sum()}")
xs = x[s][flip]
print(" flips by x bin (100):", {int(b * 100): int(c) for b, c in zip(*np.unique(xs // 100, return_counts=True))})
print(" without 447 -> with 447:", {f"{NAMES[i]}->{NAMES[j]}": int(c) for (i, j), c in
                                     zip(*np.unique(np.stack([a1[flip], a0[flip]], 1), axis=0, return_counts=True)) if c >= 10})
print(f" mean contribution of 447 to Q[R+A+B]-Q[R+B] in HIGH active rows: {(h[s, 447] * (W9[4, 447] - W9[3, 447])).mean():.2f}")

print("\n== 5. LOW regime: mean centered contribution per action from 148, 432, 137, 244 (and their sum)")
for u in (148, 432, 137, 244):
    c = h[low, u][:, None] * C9[:, u][None, :]
    print(f" {u:4d}: " + " ".join(f"{NAMES[k]}:{c[:, k].mean():+.2f}" for k in (4, 3, 2, 5, 9, 11, 0)))
c = h[low][:, [148, 432, 137, 244]] @ C9[:, [148, 432, 137, 244]].T
print(" sum : " + " ".join(f"{NAMES[k]}:{c[:, k].mean():+.2f}" for k in (4, 3, 2, 5, 9, 11, 0)))
print(" for reference, centered 9.bias: " + " ".join(f"{NAMES[k]}:{(b9 - b9.mean())[k]:+.2f}" for k in (4, 3, 2, 5, 9, 11, 0)))
print(" HIGH regime, same units:")
for u in (148, 432, 137, 244):
    c = h[high, u][:, None] * C9[:, u][None, :]
    print(f" {u:4d}: " + " ".join(f"{NAMES[k]}:{c[:, k].mean():+.2f}" for k in (4, 3, 2, 5, 9, 11, 0)))

print("\n== 6. Unit 432 / 137 at the base of pipe 3 (x 715-723) vs at the left screen edge of the loop (x 605-615)")
for lo, hi in ((715, 723), (605, 615), (885, 898), (808, 816)):
    s = (x >= lo) & (x <= hi)
    print(f" x {lo}-{hi}: rows {s.sum():5d} | mean h 432 {h[s, 432].mean():5.1f}  137 {h[s, 137].mean():5.1f}  244 {h[s, 244].mean():5.1f}  "
          f"148 {h[s, 148].mean():5.1f} | Qmax med {np.median(qmax[s]):5.1f}")

print("\n== 7. Unit 159 / 307 around pipe 1 (x 400-450)")
for u in (159, 307):
    s = (h[:, u] > 0)
    xs = x[s]
    print(f" {u}: active rows by x bin(50): " + str({int(b * 50): int(c) for b, c in zip(*np.unique(xs // 50, return_counts=True))}))
