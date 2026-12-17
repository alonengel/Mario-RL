"""Call-5 deaths: for every game, the last decisions before the end, with every step-4 decision (U12 / G1R decides the
try4 greedy on the recorded observation) within the last N decisions, random actions and A-held landings, plus:
  * per-zone maxima of pre122 (all rows) and pre227 (rows whose greedy action without U12 is Left), calls 0-5;
  * Down actions on the pipe-4 top (x 905-944, feet 48-51) in call 5 (bonus-pipe entry risk);
  * Fisher exact tests for the pit-1 counts (call 4 vs call 5).
Usage: python work/analysis/critic3/q10_deaths.py [N]"""
import sys
from math import comb

import numpy as np

from q00_lib import load, SH, HA, HL, ZNAMES, edit_term, state_str

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
d = load(5)
q4 = d["Q_try4"].astype(np.float64)
g4 = q4.argmax(1)
decU = ((q4 - edit_term(d, "U12")).argmax(1) != g4) & ~d["random"]
decG = ((q4 - edit_term(d, "G1R")).argmax(1) != g4) & ~d["random"]
print(f"=== call 5: step-4 decisions within the last {N} decisions of each game")
for ep in range(30):
    r = d["res"]["episodes"][ep]
    m = np.flatnonzero(d["episode"] == ep)
    last = m[d["step"][m] >= r["length"] - N]
    du = [f"s{d['step'][i]}x{d['x_before'][i]}" for i in last if decU[i]]
    dg = [f"s{d['step'][i]}x{d['x_before'][i]}" for i in last if decG[i]]
    rnd = [f"{SH[d['action'][i]]}*s{d['step'][i]}x{d['x_before'][i]}" for i in last if d["random"][i]]
    print(f"e{ep:2d} max {r['max_x']:4d} {r['end']:5s} zone {ZNAMES[int(np.searchsorted([z[2] for z in __import__('q00_lib').ZONES], r['max_x'], side='right'))]:7s} "
          f"| U12 {du} | G1R {dg} | random {rnd}")

print("\n=== per-zone maxima over calls 0-5")
print("zone     | pre122 max (all rows) | rows > 18.5 | pre227 max on greedy-Left-without-U12 rows | rows > 16")
P122, P227, Z, GL = [], [], [], []
for c in range(6):
    dc = load(c)
    q = dc["Q_try4"].astype(np.float64)
    g0 = (q - edit_term(dc, "U12")).argmax(1)
    P122.append(dc["pre4"][:, 5] + 18.5)
    P227.append(dc["pre4"][:, 12] + 16)
    Z.append(dc["zone"])
    GL.append(HL[g0] & ~dc["random"])
P122, P227, Z, GL = map(np.concatenate, (P122, P227, Z, GL))
for z in range(len(ZNAMES)):
    m = Z == z
    if not m.any():
        continue
    ml = m & GL
    print(f"{ZNAMES[z]:8s} | {P122[m].max():7.2f} | {(P122[m] > 18.5).sum():4d} | "
          f"{(P227[ml].max() if ml.any() else float('nan')):7.2f} (n {ml.sum():4d}) | {(P227[ml] > 16).sum():3d}")

print("\n=== Down on the pipe-4 top in call 5 (x 905-944, feet 48-51)")
m = np.flatnonzero((d["x_before"] >= 905) & (d["x_before"] <= 944) & (d["mario_row_bottom"] >= 48)
                   & (d["mario_row_bottom"] <= 51) & (d["action"] == 10))
print(f"  {len(m)} rows: " + ", ".join(f"e{d['episode'][i]} s{d['step'][i]} x{d['x_before'][i]} {state_str(d, i)}"
                                        f"{' random' if d['random'][i] else ''}" for i in m))


def fisher_one_sided(a, b, c, dd):
    """P(X >= a) for the 2x2 table [[a, b], [c, dd]] (hypergeometric, first row fixed)."""
    n1, n2, k = a + b, c + dd, a + c
    tot = comb(n1 + n2, k)
    return sum(comb(n1, x) * comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / tot


print("\n=== Fisher exact (one-sided)")
print(f"  pit-1 deaths, call 4 4/15 vs call 5 2/17: p = {fisher_one_sided(4, 11, 2, 15):.3f}")
print(f"  network-made pit-1 deaths (hop + F2), call 4 4/15 vs call 5 0/17: p = {fisher_one_sided(4, 11, 0, 17):.3f}")
print(f"  2+ greedy brakes on pipe 4, call 4 7/15 vs call 5 0/17: p = {fisher_one_sided(7, 8, 0, 17):.4f}")
print(f"  landing x >= 985, call 4 11/15 vs call 5 17/17 (lower in call 4): p = {fisher_one_sided(4, 11, 0, 17):.3f}")
print(f"  pair deaths, call 5 6/12 vs call 4 1/6: p = {fisher_one_sided(6, 6, 1, 5):.3f}")
print(f"  first-Goomba deaths, call 4 5/30 vs call 5 2/30: p = {fisher_one_sided(5, 25, 2, 28):.3f}")
