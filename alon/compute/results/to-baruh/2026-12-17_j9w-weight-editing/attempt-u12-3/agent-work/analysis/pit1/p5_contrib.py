"""Per-unit contributions to Q differences at the critical pit-approach decisions (exact float32 hidden).
Part A: ep 6 (call 1) braking rows x 1085 / 1096 / 1104, L vs R+A+B and L vs R+B, plus the same quantities at the
        other braking rows, the airborne apex rows of normal crossings and ep 8's edge press.
Part B: group means of contributions (chosen-type action vs alternative), top units.
python work/analysis/pit1/p5_contrib.py"""
import numpy as np

from p5_groups import D, at, groups
from pitcommon import NAMES, SHORT
from pitcommon2 import H

HC = {0: H(0), 1: H(1)}
NOOP, R, RA, RB, RAB, A, L, LA, LB, LAB = range(10)


def row_q(call, r):
    Hc = HC[call]
    return Hc["q"][Hc["pos"][int(r)]]


def decompose(call, r, a, b, top=8):
    Hc = HC[call]
    j = Hc["pos"][int(r)]
    h = Hc["h"][j]
    c = h * (Hc["W9"][a] - Hc["W9"][b])
    bias = Hc["b9"][a] - Hc["b9"][b]
    o = np.argsort(-np.abs(c))[:top]
    return c.sum() + bias, bias, [(int(u), c[u], h[u]) for u in o]


def show(call, r, a, b, top=8):
    d = D(call)
    tot, bias, lst = decompose(call, r, a, b, top)
    print(f"  c{call} e{d['ep'][r]:2d} x{d['x'][r]} {d['phase'][r]} act {SHORT[NAMES[d['act'][r]]]:4s} "
          f"Q{row_q(call, r).max():6.1f}  {NAMES[a]}-{NAMES[b]} = {tot:+6.2f} (bias {bias:+.2f}) | "
          + " ".join(f"u{u}:{c:+.2f}(h{h:.1f})" for u, c, h in lst))


print("=== Part A: braking rows (ground, L-family chosen) ===")
for spec in [(1, 6, 1085), (1, 6, 1096), (1, 6, 1104)]:
    c, r = at(*spec)
    show(c, r, L, RAB, 10)
    show(c, r, L, RB, 10)
print("--- other ground braking rows")
for c, r in groups()["BRAKE_G"]:
    show(c, r, L, RAB)
print("--- ep 8 edge press x1098 (RAB chosen) and its previous row; call 0 ep 2 x1096, ep 17 x1091")
for spec in [(1, 8, 1091), (1, 8, 1098), (0, 2, 1096), (0, 17, 1091)]:
    c, r = at(*spec)
    show(c, r, L, RAB)
print("--- airborne apex rows of normal crossings (same x range)")
for c, r in groups()["APEX_AIR"]:
    show(c, r, L, RAB)

print("\n=== Part B: group means of per-unit contributions ===")
PAIRS = {
    "BRAKE_G": [(L, RAB), (L, RB)],
    "APEX_AIR": [(L, RAB), (L, RB)],
    "TRAP_G": [(RAB, RB), (L, RAB)],
    "TAKEOFF": [("arg", RB)],
    "HOLD2": [("arg", RB)],
    "EDGE_PRESS": [(RAB, L), (RAB, RB)],
    "EARLY_PRESS": [(RAB, RB)],
    "CUT": [(RB, RAB)],
    "AIRPRESS": [(RAB, RB)],
    "RELEASE_AT_LANDING": [(RB, RAB)],
}
G = groups()
alln = {}
for name, pairs in PAIRS.items():
    rows = G[name]
    for a, b in pairs:
        cs, tots, biases, hs = [], [], [], []
        for c, r in rows:
            aa = int(np.argmax(row_q(c, r))) if a == "arg" else a
            Hc = HC[c]
            j = Hc["pos"][int(r)]
            cs.append(Hc["h"][j] * (Hc["W9"][aa] - Hc["W9"][b]))
            biases.append(Hc["b9"][aa] - Hc["b9"][b])
            hs.append(Hc["h"][j])
        cs = np.array(cs)
        hs = np.array(hs)
        tot = cs.sum(1) + np.array(biases)
        m = cs.mean(0)
        o = np.argsort(-np.abs(m))[:12]
        an = "argmax" if a == "arg" else NAMES[a]
        print(f"{name:18s} n={len(rows):2d} {an}-{NAMES[b]}: mean {tot.mean():+6.2f} (min {tot.min():+.2f} max {tot.max():+.2f}), "
              f"bias {np.mean(biases):+.2f}")
        print("     " + " ".join(f"u{u}:{m[u]:+.2f}(h{hs[:, u].mean():.1f},on{(hs[:, u] > 0).mean() * 100:.0f}%)" for u in o))
