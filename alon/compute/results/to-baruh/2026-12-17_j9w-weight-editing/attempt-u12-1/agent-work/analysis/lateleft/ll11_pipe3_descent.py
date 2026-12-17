"""Descent after pipe 3 (into the gap 3-4): for every game of calls 0-3 that got past x 767, the air decisions from
x 722 to the first ground landing beyond pipe 3: left actions (greedy/random), the landing x and speed, A held at
landing, and the outcome (crossed pipe 4 = max x > 943, or the death x).
Usage: python work/analysis/lateleft/ll11_pipe3_descent.py"""
import numpy as np
from lllib import load, LEFT, NAMES, HOLDS_A

allr = []
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, res = d["tr"], d["z"], d["res"]
    print(f"\n=== call {call}")
    for e in range(30):
        mx = res["episodes"][e]["max_x"]
        if mx <= 767:
            continue
        r = np.flatnonzero(tr["episode"] == e)
        xb = tr["x_before"][r]
        k = np.flatnonzero(xb > 767)
        if not len(k):
            continue
        k1 = k[0]
        k0 = k1
        while k0 > 0 and xb[k0 - 1] >= 722:
            k0 -= 1
        feet = z["mario_row_bottom"][r]
        og = z["on_ground"][r].astype(bool)
        kl = None
        for kk in range(k1, len(r)):
            if og[kk] and feet[kk] >= 70:
                kl = kk
                break
        end = kl if kl is not None else len(r)
        lefts = [f"{int(tr['step'][r[kk]])}:{int(xb[kk])}:{NAMES[int(tr['action'][r[kk]])]}"
                 f"{'*' if tr['random'][r[kk]] else ''}" for kk in range(k1, end) if int(tr['action'][r[kk]]) in LEFT]
        ng = sum(1 for kk in range(k1, end) if int(tr['action'][r[kk]]) in LEFT and not tr['random'][r[kk]])
        out = "crossed p4" if mx > 943 else f"died {mx}"
        if kl is None:
            print(f"g{e:2d} no landing; lefts {' '.join(lefts)} | {out}")
            continue
        ah = bool(HOLDS_A[int(tr['action'][r[kl - 1]])])
        print(f"g{e:2d} land x {int(xb[kl]):4d} dx {z['dx_prev'][r[kl]]:3.0f} Aheld {str(ah):5s} greedy-lefts {ng} | "
              f"{' '.join(lefts)[:70]:70s} | {out}")
        allr.append((call, e, ng, int(xb[kl]), ah, mx > 943))
print("\nsummary (all calls): ")
for lab, sel in (("with greedy left in the descent", [t for t in allr if t[2] > 0]),
                 ("without", [t for t in allr if t[2] == 0])):
    print(f"  {lab}: n {len(sel)}, crossed pipe 4 {sum(t[5] for t in sel)}, landing x median "
          f"{np.median([t[3] for t in sel]) if sel else float('nan'):.0f}, A held at landing {sum(t[4] for t in sel)}")
