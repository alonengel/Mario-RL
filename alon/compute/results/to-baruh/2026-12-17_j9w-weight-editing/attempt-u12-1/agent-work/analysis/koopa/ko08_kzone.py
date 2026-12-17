"""All Koopa-zone rows (x 1540-1700, Koopa seen, 0 < dK <= 130) of all far games (calls 0, 2, 4, 5): state, recorded and try4
actions, a_pref, RB_need, and the pre-activations of a list of units. Marks: TK (Koopa F2 row), TOFF (try4 take-off),
K13 (k1-k3 hold).
Usage: python work/analysis/koopa/ko08_kzone.py [U U ...] > work/analysis/koopa/out_ko08_kzone.txt
"""
import sys
import numpy as np
from kolib import HERE, short

U = [int(a) for a in sys.argv[1:]] or [159, 382, 122, 129, 93, 26, 335, 370, 367, 349, 510]
S = dict(np.load(HERE / "sets.npz"))
m = np.flatnonzero((S["x"] >= 1540) & (S["x"] < 1700) & (S["dK"] > 0) & (S["dK"] <= 130))
print("units:", U)
last = None
for p in m:
    key = (S["call"][p], S["ep"][p])
    if key != last:
        print(f"=== c{key[0]} e{key[1]}")
        last = key
    st = "G" if S["ground"][p] else ("^" if S["asc"][p] else ("v" if S["desc"][p] else "-"))
    mk = "TK " if S["TK"][p] else ("TOF" if S["TOFF"][p] else ("K13" if S["K13"][p] else "   "))
    print(f" {mk} s{S['step'][p]:4d} x{S['x'][p]:5d} ft{S['feet'][p]:3d} {st}{'CJ' if S['can_jump'][p] else '  '} "
          f"Ah{S['ah'][p]:+d} k{S['k'][p]:+d} rec {short(S['rec'][p]):>3s}{'*' if S['rnd'][p] else ' '} g4 {short(S['g4'][p]):>3s} "
          f"ap {S['ap4'][p]:+6.2f} rbn {S['rbn4'][p]:6.2f} dK {S['dK'][p]:+5.0f} | "
          + " ".join(f"{S['pre'][p, u]:+6.1f}" for u in U))
