"""Offline replay of pit candidates on the recorded observations of BOTH calls against the step-1 network.

For every valid row (4 recorded pictures) the step-1 greedy action g0 (exact, from cache_CALL.npz) is compared
with the candidate's greedy action g1. With --npz FILE the candidate is the saved weight file and Q is recomputed
with forward() on all rows (exactness check of the cached replay); otherwise the cached exact replay is used.
Situations (first match): STUCK (qmax < 5), G1 (x 200-350), PIPES (x 350-940), P1 (pit-1 run-up and crossing,
x 940-1150), BRICKS (1150-1262), P2OUT (pit-2 outer run-up, x 1262-1340), P2IN (1340-1430), BEYOND (>= 1430), START (< 200).
Each split into ground level (feet 70-74) / air / unknown.
Reports per situation: rows, greedy changes, A->nonA (release) flips, nonA->A (press) flips, Left->nonLeft flips,
and lists every changed row in the pit zones plus the G1 / pipes changes with the A state.
Usage: python replay.py CAND [--npz FILE]   (CAND from cands.py, e.g. P2OUT, EDGE, P2BOTH)"""
import sys
import numpy as np
from pitlib import load, SHORT, HOLDS_A, HOLDS_L, HERE, load_weights, TRY1, obs_for, qh
import cands

name = sys.argv[1]
npz = sys.argv[sys.argv.index("--npz") + 1] if "--npz" in sys.argv else None
spec = cands.CANDS[name]
ZONES = [("START", 0, 200), ("G1", 200, 350), ("PIPES", 350, 940), ("P1", 940, 1150), ("BRICKS", 1150, 1262),
         ("P2OUT", 1262, 1340), ("P2IN", 1340, 1430), ("BEYOND", 1430, 10**5)]
tot = {}
changed_list = []
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, Q0 = c["rows"], c["Q"].astype(np.float64)
    if npz:
        w1 = load_weights(npz)
        Q1, _ = qh(w1, obs_for(tr, rows))
        Qc = cands.q_new(Q0, c["pre"], spec)
        print(f"call {call}: max |Q(forward on {npz}) - Q(cached replay)| = {np.abs(Q1 - Qc).max():.2e}, "
              f"argmax agreement {(Q1.argmax(1) == Qc.argmax(1)).mean():.5f}")
    else:
        Q1 = cands.q_new(Q0, c["pre"], spec)
    g0, g1 = Q0.argmax(1), Q1.argmax(1)
    xb = tr["x_before"][rows]
    rb = z["mario_row_bottom"][rows]
    qmax = z["qmax"][rows]
    gl = (rb >= 70) & (rb <= 74)
    air = (rb >= 0) & (rb <= 69)
    for zn, lo, hi in [("STUCK", None, None)] + ZONES:
        if zn == "STUCK":
            m = qmax < 5
        else:
            m = (qmax >= 5) & (xb >= lo) & (xb < hi)
        for sub, ms in (("gnd", gl), ("air", air), ("unk", ~gl & ~air)):
            mm = m & ms
            key = (zn, sub)
            t = tot.setdefault(key, np.zeros(6, int))
            ch = mm & (g0 != g1)
            t += [mm.sum(), ch.sum(), (ch & HOLDS_A[g0] & ~HOLDS_A[g1]).sum(), (ch & ~HOLDS_A[g0] & HOLDS_A[g1]).sum(),
                  (ch & HOLDS_L[g0] & ~HOLDS_L[g1]).sum(), (ch & ~HOLDS_L[g0] & HOLDS_L[g1]).sum()]
    for p in np.flatnonzero(g0 != g1):
        i = rows[p]
        q0 = Q0[p]
        ap0 = q0[HOLDS_A].max() - q0[~HOLDS_A].max()
        q1 = Q1[p]
        ap1 = q1[HOLDS_A].max() - q1[~HOLDS_A].max()
        changed_list.append((call, tr["episode"][i], tr["step"][i], xb[p], rb[p], z["a_held_prev"][i], SHORT[g0[p]], SHORT[g1[p]],
                             ap0, ap1, tr["random"][i], SHORT[tr["action"][i]], qmax[p]))
print(f"\n=== {name}: {spec}")
print("situation   sub    rows changed A->nonA nonA->A L->nonL nonL->L")
allt = np.zeros(6, int)
for (zn, sub), t in tot.items():
    allt += t
    if t[0]:
        print(f"{zn:9s}  {sub:4s} {t[0]:6d} {t[1]:7d} {t[2]:7d} {t[3]:7d} {t[4]:7d} {t[5]:7d}")
print(f"{'ALL':9s}       {allt[0]:6d} {allt[1]:7d} {allt[2]:7d} {allt[3]:7d} {allt[4]:7d} {allt[5]:7d}")
print("\nchanged decisions (call ep step x feet A_prev: step-1 greedy -> candidate greedy, a_pref before/after, [recorded action])")
for r in sorted(changed_list, key=lambda r: (r[3] < 940, r[0], r[1], r[2])):
    zone = next(zn for zn, lo, hi in ZONES if lo <= r[3] < hi) if r[12] >= 5 else "STUCK"
    print(f"  {zone:6s} c{r[0]} ep{r[1]:3d} s{r[2]:4d} x {r[3]:5d} feet {r[4]:3d} Aprev {r[5]:2d}: {r[6]:4s}-> {r[7]:4s} "
          f"a_pref {r[8]:+6.2f} -> {r[9]:+6.2f}  [rec {r[11]}{'*' if r[10] else ''}]")
