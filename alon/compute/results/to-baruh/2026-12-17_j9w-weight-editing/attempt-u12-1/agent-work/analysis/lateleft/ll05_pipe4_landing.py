"""Crossing of pipe 4 and the landing before pit 1: for every game (calls 0-3) that got past x 943, the decisions from
x 898 to the first ground landing beyond pipe 4: left actions used (greedy / random), speed, landing x, A held at the
landing, the next jump start (x, hold), and the pit-1 outcome.
Usage: python work/analysis/lateleft/ll05_pipe4_landing.py"""
import numpy as np
from lllib import load, LEFT, NAMES, HOLDS_A

rowsum = []
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, res = d["tr"], d["z"], d["res"]
    print(f"\n=== call {call}")
    print(f"{'g':>3s} {'lefts on/over pipe 4 (step:x:act)':52s} {'land x':>6s} {'dx':>3s} {'Aheld':>5s} | "
          f"{'next take-off x':>15s} {'hold':>4s} | pit1  max")
    for e in range(30):
        mx = res["episodes"][e]["max_x"]
        if mx <= 943:
            continue
        r = np.flatnonzero(tr["episode"] == e)
        xb = tr["x_before"][r]
        # last arrival at x >= 898 before first passing 943
        k943 = np.flatnonzero(xb > 943)
        if not len(k943):
            continue
        k1 = k943[0]
        k0 = k1
        while k0 > 0 and xb[k0 - 1] >= 880:
            k0 -= 1
        # landing: first row after k1 with feet >= 70 on ground and x > 943
        feet = z["mario_row_bottom"][r]
        og = z["on_ground"][r].astype(bool)
        kl = None
        for k in range(k1, len(r)):
            if og[k] and feet[k] >= 70:
                kl = k
                break
        lefts = []
        for k in range(k0, (kl if kl is not None else len(r))):
            a = int(tr["action"][r[k]])
            if a in LEFT:
                lefts.append(f"{int(tr['step'][r[k]])}:{int(xb[k])}:{NAMES[a]}{'*' if tr['random'][r[k]] else ''}")
        if kl is None:
            print(f"{e:3d} {' '.join(lefts)[:52]:52s} no landing found; max {mx}")
            continue
        aheld = bool(HOLDS_A[int(tr["action"][r[kl - 1]])])
        dxl = z["dx_prev"][r[kl]]
        # next jump start after landing
        js = np.flatnonzero(z["jump_start"][r[kl:]].astype(bool))
        if len(js):
            kj = kl + js[0]
            hold = 0
            while kj + hold < len(r) and HOLDS_A[int(tr["action"][r[kj + hold]])]:
                hold += 1
            tj = f"{int(xb[kj]):6d}"
        else:
            tj, hold = "     -", 0
        pit1 = "pass" if mx >= 1140 else ("DIED" if mx >= 1100 else "died<1100")
        print(f"{e:3d} {' '.join(lefts)[:52]:52s} {int(xb[kl]):6d} {dxl:3.0f} {str(aheld):>5s} | {tj:>15s} {hold:4d} | "
              f"{pit1:5s} {mx}")
        rowsum.append((call, e, len(lefts), int(xb[kl]), aheld, mx))

print("\nsummary: landing x vs pit-1 outcome (all calls)")
for lo, hi in ((944, 970), (970, 985), (985, 1000), (1000, 1100)):
    s = [t for t in rowsum if lo <= t[3] < hi]
    if s:
        print(f"  landing {lo}-{hi}: n {len(s)}, with left on/over pipe 4 {sum(t[2] > 0 for t in s)}, "
              f"A held at landing {sum(t[4] for t in s)}, passed pit 1 {sum(t[5] >= 1140 for t in s)}")
