"""For a thresholded copy relu(pre_u - T) pushing action A by delta, list at the pivotal rows the activation of the
copy and the delta needed to make A greedy (= (max Q - Q[A]) / copy), plus the same for rows that must NOT flip.
Also checks that the reserved dead units 1, 2, 3 have pre-activation < 0 in every row of both calls.
Usage: python needed_delta.py U T ACTION"""
import sys
import numpy as np
from pitlib import load, SHORT, HERE

u, T, act = int(sys.argv[1]), float(sys.argv[2]), SHORT.index(sys.argv[3])
# pivotal rows: (call, ep, step, wanted 'flip' or 'keep', note)
PIV = [
    # pit 2 outer approach: hop take-offs, descent re-presses, F2 landings (want release = flip to non-A)
    (1, 3, 211, "flip", "hop take-off d81"), (1, 3, 213, "flip", "re-press d57"), (1, 3, 215, "flip", "re-press d33"),
    (1, 3, 216, "flip", "re-press d21"),
    (1, 24, 309, "flip", "hop take-off d99"), (1, 24, 312, "flip", "re-press d69"), (1, 24, 314, "flip", "re-press d45"),
    (1, 24, 315, "flip", "landing A held d33"),
    (1, 26, 201, "flip", "hop take-off d108"), (1, 26, 206, "flip", "re-press d60"), (1, 26, 207, "flip", "re-press d48"),
    (1, 26, 208, "flip", "re-press d36"),
    (1, 6, 194, "flip", "hop take-off LA d104"), (1, 6, 195, "flip", "hop k1 d93"), (1, 6, 201, "flip", "re-press d22"),
    (0, 17, 365, "flip", "A-only take-off d49"), (0, 17, 366, "flip", "k1 d37"),
    # pit 2 regular take-offs that must stay
    (1, 5, 311, "keep", "regular take-off d27"), (1, 5, 312, "keep", "k1 d15"), (0, 2, 372, "keep", "regular take-off d24"),
    (0, 2, 373, "keep", "k1 d12"),
    # pit-2 edge left steering (want right action)
    (0, 17, 368, "edge", "L at d13"), (0, 17, 369, "edge", "LA at d2"), (0, 17, 370, "edge", "LA at d-7"),
    (1, 5, 313, "edge", "L at d3"), (1, 5, 314, "edge", "L at d-8"), (0, 2, 374, "edge", "LA at d0"),
    # pit 1
    (1, 17, 161, "edge", "pit1 landing L at d4 (A released)"), (1, 26, 184, "edge", "pit1 apex L"), (1, 3, 193, "edge", "pit1 apex L"),
    (1, 24, 293, "edge", "pit1 apex L"), (1, 6, 174, "edge", "pit1 apex LA"),
    (1, 1, 117, "flip", "pit1 F2 ground d41"), (1, 1, 119, "flip", "pit1 F2 ground d21"), (0, 26, 220, "flip", "pit1 F2 ground d71"),
    (0, 26, 225, "flip", "pit1 F2 ground d14"),
]
cache = {c: dict(np.load(HERE / f"cache_{c:03d}.npz")) for c in (0, 1)}
for c in (0, 1):
    pre = cache[c]["pre"]
    print(f"call {c}: max pre-activation of units 1,2,3: {pre[:, 1].max():.3f} {pre[:, 2].max():.3f} {pre[:, 3].max():.3f}")
data = {c: load(c) for c in (0, 1)}
print(f"\ncopy of unit {u} with threshold {T}, pushing {SHORT[act]}")
print("call ep step  kind  note                          greedy  copy   Q[greedy]-Q[A]  delta_needed")
for c, e, s, kind, note in PIV:
    res, tr, z = data[c]
    i = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0]
    rows = cache[c]["rows"]
    p = np.searchsorted(rows, i)
    if p >= len(rows) or rows[p] != i:
        print(f"  c{c} ep{e} s{s}: not a valid row")
        continue
    q = cache[c]["Q"][p].astype(np.float64)
    g = int(np.argmax(q))
    cp = max(cache[c]["pre"][p, u] - T, 0.0)
    gap = q[g] - q[act]
    need = gap / cp if cp > 0 else np.inf
    print(f"  c{c} ep{e:3d} s{s:4d} {kind:5s} {note:30s} {SHORT[g]:4s} {cp:6.2f} {gap:8.2f}      {need:8.3f}")
