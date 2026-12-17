"""Where is unit 122 ('Goomba 6-22 columns ahead while on the ground') high, calls 0-4 (try3 pre-activations)?
Rows with pre122 > THR, grouped by zone and situation: ground with A held before (F2 holds), take-off rows (can_jump and
try3 presses A), K1-K3 holds, other ground, air. For take-off and F2 rows: a_pref and RB_need (= Q3[greedy] - Q3[R+B]).
Usage: python work/analysis/landing/la15_u122_high.py [THR] [--list]"""
import sys

import numpy as np

from lalib import HERE, CALLS, load, HA, ZNAMES, SH

thr = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 15.0
lst = "--list" in sys.argv
S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
recs = []
for c in CALLS:
    d = load(c)
    p = d["pre3"][:, 122].astype(np.float64)
    q = d["Q3"].astype(np.float64)
    g = q.argmax(1)
    ap = q[:, HA].max(1) - q[:, ~HA].max(1)
    rbn = q.max(1) - q[:, 3]
    og = d["s_on_ground"].astype(bool)
    ahp = d["s_a_held_prev"]
    kset = S["set"][S["call"] == c]
    for k in np.flatnonzero(p > thr):
        if og[k] and ahp[k] == 1 and HA[g[k]]:
            sit = "F2hold"
        elif d["s_can_jump"][k] and HA[g[k]]:
            sit = "TAKEOFF"
        elif kset[k] in (sid["K1"], sid["K2"], sid["K3"]):
            sit = "K1-3"
        elif og[k]:
            sit = "ground-other"
        else:
            sit = "air-other"
        recs.append((c, d["episode"][k], d["step"][k], d["x_before"][k], ZNAMES[d["zone"][k]], sit, p[k], ap[k], rbn[k],
                     SH[g[k]], bool(d["random"][k]), d["ep_end"][k], d["ep_max"][k]))
print(f"rows with pre122 > {thr}: {len(recs)}")
from collections import Counter
cnt = Counter((r[4], r[5]) for r in recs)
for zn in ZNAMES:
    parts = [f"{s} {cnt[(zn, s)]}" for s in ("F2hold", "TAKEOFF", "K1-3", "ground-other", "air-other") if cnt[(zn, s)]]
    if parts:
        print(f"  {zn:8s} " + ", ".join(parts))
print("\ntake-off rows (can_jump, try3 presses A) with pre122 > thr: zone, x, pre122, a_pref, RB_need")
for r in recs:
    if r[5] == "TAKEOFF":
        print(f"  c{r[0]} e{r[1]} s{r[2]} x{r[3]} {r[4]} pre122 {r[6]:.2f} a_pref {r[7]:.2f} RB_need {r[8]:.2f} {r[9]}{'*' if r[10] else ''}")
if lst:
    print("\nF2 hold rows:")
    for r in recs:
        if r[5] == "F2hold":
            print(f"  c{r[0]} e{r[1]} s{r[2]} x{r[3]} {r[4]} pre122 {r[6]:.2f} a_pref {r[7]:.2f} RB_need {r[8]:.2f} {r[9]} end {r[11]} max {r[12]}")
