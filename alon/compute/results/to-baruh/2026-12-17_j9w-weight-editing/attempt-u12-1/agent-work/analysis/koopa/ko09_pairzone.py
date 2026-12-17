"""All rows of the far games at x XLO..XHI (default 1690-1800: ? blocks and the x-1800 Goomba pair): state, recorded and
try4 actions, a_pref, RB_need, dG1 (f05 / goomba.py), and the pre-activations of a list of units.
Marks: TOF (try4 take-off: can_jump and try4 greedy holds A), K13 (k1-k3 hold).
Usage: python work/analysis/koopa/ko09_pairzone.py [--x XLO XHI] [U U ...] > work/analysis/koopa/out_ko09_pairzone.txt
"""
import sys
import numpy as np
from kolib import HERE, short

argv = sys.argv[1:]
XLO, XHI = 1690, 1800
if "--x" in argv:
    k = argv.index("--x")
    XLO, XHI = int(argv[k + 1]), int(argv[k + 2])
    argv = argv[:k] + argv[k + 3:]
U = [int(a) for a in argv] or [189, 93, 26, 122, 129, 159, 382, 139, 213, 20]
S = dict(np.load(HERE / "sets.npz"))
far = set()
for c, e in zip(S["call"], S["ep"]):
    pass
m = np.flatnonzero((S["x"] >= XLO) & (S["x"] < XHI) & np.isin(S["call"], [0, 2, 4, 5]))
# keep only far games (episodes that crossed x 1540)
keep = []
games = set(zip(S["call"][(S["x"] >= 1540)], S["ep"][(S["x"] >= 1540)]))
for p in m:
    if (S["call"][p], S["ep"][p]) in games:
        keep.append(p)
print("units:", U)
last = None
for p in keep:
    key = (S["call"][p], S["ep"][p])
    if key != last:
        print(f"=== c{key[0]} e{key[1]}")
        last = key
    st = "G" if S["ground"][p] else ("^" if S["asc"][p] else ("v" if S["desc"][p] else "-"))
    mk = "TOF" if S["TOFF"][p] else ("K13" if S["K13"][p] else "   ")
    print(f" {mk} s{S['step'][p]:4d} x{S['x'][p]:5d} ft{S['feet'][p]:3d} {st}{'CJ' if S['can_jump'][p] else '  '} "
          f"Ah{S['ah'][p]:+d} k{S['k'][p]:+d} rec {short(S['rec'][p]):>3s}{'*' if S['rnd'][p] else ' '} g4 {short(S['g4'][p]):>3s} "
          f"ap {S['ap4'][p]:+6.2f} rbn {S['rbn4'][p]:6.2f} dK {S['dK'][p]:+5.0f} dG1 {S['dG1'][p]:+5.0f} | "
          + " ".join(f"{S['pre'][p, u]:+6.1f}" for u in U))
