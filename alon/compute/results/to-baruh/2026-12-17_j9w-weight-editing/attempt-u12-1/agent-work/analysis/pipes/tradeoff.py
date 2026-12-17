"""Classify every greedy-decision change of a candidate by its consequence for jumping.
Usage: python tradeoff.py CALL CAND [CAND ...]
Only changes that flip A-holding status matter for jump physics. For a row i (base greedy g0, edited greedy g1):
  HOLD  airborne, A held continuously since a take-off 1..6 decisions ago (ksince>=1) and still rising or at apex
        (dy <= 0), base releases A, edit holds A                         -> good (longer jump)
  PRESS airborne, NOT in such an ascent (falling/after a release/after walking off), previous action did NOT hold A,
        base does not press A, edit presses A                            -> bad if a landing follows before the next
        non-A decision (A held at landing); reported with the number of decisions to the next landing
  SUPP  previous action held A, base releases A (non-A), edit holds A, and NOT in a rising ascent
        (falling, landing frame, on ground)                              -> bad when the base release was followed by
        a jump start within the next 2 decisions ('productive release'); reported
  JUMP  on ground, previous action did not hold A, base non-A, edit A  -> a new take-off (good near tall pipes;
        elsewhere: changes the route)
  REL   edit releases A where base held it (not expected for these candidates)
Also lists them by x-region (pipe-3/4 zones, first Goomba area, others)."""
import sys
import numpy as np
from common import load, base, obs_for, valid_rows, qh, HOLDS_A, SHORT, HERE
import candidates

call = int(sys.argv[1])
res, tr, z = load(call)
rows = valid_rows(tr)
c = np.load(HERE / f"replay_base_{call:03d}.npz")
Q0, H0 = c["Q"], c["H"]
w0 = base()
K = dict(np.load(HERE / f"ksince_{call:03d}.npz"))
ep, st, xb, act = tr["episode"], tr["step"], tr["x_before"], tr["action"]
og = z["on_ground"].astype(bool)
dy = z["dy"]
n = len(ep)


def region(x):
    if 640 <= x < 722 or 820 <= x < 898:
        return "P34"
    if 715 <= x <= 723 or 890 <= x <= 899:
        return "BASE"
    if 200 <= x < 330:
        return "G1"
    return "other"


def next_landing(i):
    k = 1
    while i + k < n and ep[i + k] == ep[i] and st[i + k] == st[i] + k:
        if og[i + k]:
            return k
        k += 1
    return -1


for name in sys.argv[2:]:
    desc, make = candidates.CANDS[name]
    w1 = make(base())
    if candidates.needs_forward(w1, w0):
        Q1, _ = qh(w1, obs_for(tr, rows))
    else:
        Q1 = H0.astype(np.float64) @ w1["9.weight"].T.astype(np.float64) + w1["9.bias"].astype(np.float64)
    g0, g1 = Q0.argmax(1), Q1.argmax(1)
    flip = np.flatnonzero(HOLDS_A[g0] != HOLDS_A[g1])
    counts = {}
    lines = []
    for p in flip:
        i = rows[p]
        prevA = z["a_held_prev"][i] == 1
        rising = (K["ksince"][i] >= 1) and (dy[i] <= 0 if not np.isnan(dy[i]) else True)
        if not HOLDS_A[g1[p]]:
            kind = "REL"
        elif og[i] and not prevA:
            kind = "JUMP"
        elif rising and prevA and not og[i]:
            kind = "HOLD"
        elif not prevA:
            kind = "PRESS"
        else:
            # base released after holding: was that release productive (jump start within 2 decisions)?
            prod = any(i + k < n and ep[i + k] == ep[i] and z["jump_start"][i + k] for k in (1, 2))
            kind = "SUPP*" if prod else "SUPP"
        reg = region(xb[i])
        counts[(kind, reg)] = counts.get((kind, reg), 0) + 1
        extra = ""
        if kind == "PRESS":
            extra = f"landing in {next_landing(i)}"
        lines.append(f"  {kind:5s} {reg:5s} ep {ep[i]:2d} s {st[i]:4d} x {xb[i]:4d} row {z['mario_row_bottom'][i]:3d} dy {dy[i]:3.0f} "
                     f"{'G' if og[i] else '.'} prev {SHORT[z['prev_action'][i]] if z['prev_action'][i] >= 0 else '-':>3s} "
                     f"base {SHORT[g0[p]]:3s} -> {SHORT[g1[p]]:3s} {'(random row)' if tr['random'][i] else ''} {extra}")
    print(f"\n=== {name}: {desc}\n  A-status flips: {len(flip)}")
    for kind in ("HOLD", "JUMP", "PRESS", "SUPP", "SUPP*", "REL"):
        parts = [f"{reg}:{counts[(kind, reg)]}" for reg in ("P34", "BASE", "G1", "other") if (kind, reg) in counts]
        if parts:
            print(f"  {kind:5s} " + " ".join(parts))
    print("\n".join(lines))
