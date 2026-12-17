"""Ledger of the step-1 C1 unit (unit 0 = relu(pre153 - 12) -> R+A+B +0.35) in calls 2 and 3 (the networks that played).
Every non-random decision that unit 0 decides is classified:
  take-off  : on the ground, A released in the previous decision, the new action holds A (a jump starts)
  air-hold  : ascending, A held before (keeps the jump going)
  F2-risk   : descending / on the ground with A held before, new action holds A while the old did not (keeps A through
              a landing: the landing will not allow a jump)
  A-same    : A status unchanged (only B / direction changes)
and listed with the zone and the game's max x. Also counts the rows where unit 0 is active at all by state.
Usage: python work/analysis/critic/c28_c1_ledger.py"""
import numpy as np

from crlib import load, nets, ZNAMES, SH, HA, CALL_NET

W = nets()
for call in (2, 3):
    d = load(call)
    net = CALL_NET[call]
    W9 = W[net]["9.weight"].astype(np.float64)
    pre = d["pre2"].astype(np.float64)
    Q = d[f"Q_{net}"].astype(np.float64)
    h = np.maximum(pre[:, 0], 0)
    Q0 = Q - h[:, None] * W9[:, 0][None, :]
    g, g0 = Q.argmax(1), Q0.argmax(1)
    dec = np.flatnonzero((g != g0) & ~d["random"])
    cnt = {}
    print(f"\n=== call {call} ({net}): unit 0 decides {len(dec)} non-random decisions")
    for i in dec:
        gnd = bool(d["on_ground"][i])
        asc, desc = bool(d["ascending"][i]), bool(d["descending"][i])
        pa = int(d["a_held_prev"][i])
        if HA[g[i]] == HA[g0[i]]:
            cls = "A-same"
        elif gnd and pa == 0:
            cls = "take-off"
        elif asc and pa == 1:
            cls = "air-hold"
        elif (desc or gnd) and pa == 1:
            cls = "F2-risk"
        else:
            cls = "other"
        cnt[cls] = cnt.get(cls, 0) + 1
        if cls in ("F2-risk", "take-off", "other"):
            st = "gnd" if gnd else ("asc" if asc else ("desc" if desc else "air"))
            print(f"   {cls:8s} ep{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} "
                  f"{st:4s} {SH[g0[i]]}->{SH[g[i]]} game max x {d['ep_max'][i]}")
    print("   counts:", cnt)
