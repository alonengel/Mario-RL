"""Gate statistics for a thresholded copy g = relu(pre_u - T) of unit u (exact try2 pre-activations, g12 cache), as an
"allow the apex brake" unit pushing L+A (action 7).
For APEX23 rows (g09 definition): g, try2's lead of L+A over the best non-Left action (L2), and the push needed so that
L+A wins (a) on try2 as it is (need_a = -L2 if L2 < 0 else 0), (b) under a global Left veto of VETO (need_b = VETO - L2).
For every other row where g > 0: x, state, try2 lead of L+A over the best action that is not L+A... the largest push
that keeps the decision unchanged (try2: allow_a = -(Q[L+A] - max other)), and under the veto (allow_b = allow_a + VETO
when the current best is not Left; if the best action is itself Left under try2, the veto removes it anyway).
Prints the ratio statistics: need / g at the apex and allow / g elsewhere.
Usage: python work/analysis/gap23/g13_gate.py UNIT T [VETO]"""
import sys
import numpy as np
from g23lib import load, HERE, SHORT, HOLDS_L, vstate

u, T = int(sys.argv[1]), float(sys.argv[2])
VETO = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
A = dict(np.load(HERE / "apex_sets.npz"))
LA = 7
need_a, need_b, allow_a, allow_b = [], [], [], []
apex_total = apex_on = 0
others = []
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, pre, q = c["rows"], c["pre"], c["q"].astype(np.float64)
    gval = np.maximum(pre[:, u] - T, 0)
    apex = A[f"apex_{call}"][rows]
    nonleft = ~HOLDS_L
    best_nl = q[:, nonleft].max(1)
    lead_la = q[:, LA] - best_nl                       # L+A against the best non-Left action
    other_best = np.max(np.where(np.arange(12)[None, :] == LA, -np.inf, q), axis=1)
    margin_la = q[:, LA] - other_best                  # > 0: L+A is greedy under try2
    apex_total += apex.sum()
    for k in np.flatnonzero(apex):
        if gval[k] > 0:
            apex_on += 1
            need_a.append(max(0.0, -margin_la[k]) / gval[k])
            # under the veto all Left actions lose VETO; L+A must beat the best non-Left action
            need_b.append(max(0.0, VETO - lead_la[k]) / gval[k])
    for k in np.flatnonzero(~apex & (gval > 0)):
        i = rows[k]
        # try2: push p on L+A changes the decision if p > -margin_la (when L+A is not already greedy)
        al_a = (-margin_la[k]) / gval[k] if margin_la[k] < 0 else 0.0
        # veto: L+A loses VETO; it becomes greedy if p > VETO - lead_la (it must beat the best non-Left)
        al_b = (VETO - lead_la[k]) / gval[k]
        allow_a.append(al_a)
        allow_b.append(al_b)
        others.append((call, int(tr["episode"][i]), int(tr["step"][i]), int(tr["x_before"][i]), int(z["mario_row_bottom"][i]),
                       vstate(z, i), SHORT[int(q[k].argmax())], gval[k], lead_la[k], al_a, al_b))
need_a, need_b = np.array(need_a), np.array(need_b)
print(f"unit {u} T {T}: APEX23 rows {apex_total}, with g > 0: {apex_on}")
if len(need_b):
    print(f"  need/g at apex rows: try2 (to make L+A greedy) max {need_a.max():.3f} (rows needing a push: {(need_a > 0).sum()});"
          f"  veto {VETO}: quantiles 50/90/max {np.quantile(need_b, .5):.3f} {np.quantile(need_b, .9):.3f} {need_b.max():.3f}")
print(f"  other rows with g > 0: {len(others)}")
others.sort(key=lambda r: r[10])
print("  most sensitive other rows (smallest allowed push per unit of g under the veto):")
for r in others[:25]:
    print(f"   c{r[0]} e{r[1]:2d} s{r[2]:4d} x{r[3]:4d} ft{r[4]:3d}{r[5]} try2 greedy {r[6]:3s} g {r[7]:5.2f} LA-lead {r[8]:+6.2f}"
          f"  allow/g try2 {r[9]:.3f} veto {r[10]:.3f}")
if others:
    ab = np.array([r[10] for r in others])
    aa = np.array([r[9] for r in others if r[9] > 0])
    print(f"  allow/g under veto: min {ab.min():.3f}, p5 {np.quantile(ab, .05):.3f}; try2 (rows where L+A not greedy) min "
          f"{aa.min() if len(aa) else float('nan'):.3f}")
    xs = np.array([r[3] for r in others])
    print("  x of other rows: " + ", ".join(f"{lo}-{hi}: {((xs >= lo) & (xs < hi)).sum()}" for lo, hi in
                                           ((0, 420), (420, 586), (586, 596), (596, 641), (641, 736), (736, 5000))))
