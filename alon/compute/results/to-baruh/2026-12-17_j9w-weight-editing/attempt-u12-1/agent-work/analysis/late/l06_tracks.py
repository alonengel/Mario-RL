"""Per-decision dump of one episode in the late level: Mario state + detected objects (fragments merged).
Object format: [lx-rx rTOP-BOTTOM nPIX] in level x / picture rows; (+d) = object left edge minus Mario's x.
Usage: python work/analysis/late/l06_tracks.py CALL EP [FROM TO]"""
import sys
import numpy as np
from latelib import load, short, HERE


def merged(o, k):
    """merge fragments of one frame whose columns overlap (+-1) and rows are within 3."""
    items = [[o["lcol"][j], o["rcol"][j], o["top"][j], o["bottom"][j], o["npx"][j], o["lx"][j], o["rx"][j]] for j in k]
    changed = True
    while changed:
        changed = False
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                A, B = items[a], items[b]
                if A[0] <= B[1] + 1 and B[0] <= A[1] + 1 and A[2] <= B[3] + 3 and B[2] <= A[3] + 3:
                    items[a] = [min(A[0], B[0]), max(A[1], B[1]), min(A[2], B[2]), max(A[3], B[3]), A[4] + B[4],
                                min(A[5], B[5]), max(A[6], B[6])]
                    del items[b]
                    changed = True
                    break
            if changed:
                break
    return sorted(items, key=lambda t: t[5])


if __name__ == "__main__":
    call, e = int(sys.argv[1]), int(sys.argv[2])
    lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
    res, tr, z = load(call)
    o = dict(np.load(HERE / f"objects_{call:03d}.npz"))
    print(res["episodes"][e])
    m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
    for i in m:
        q = tr["q"][i]
        od = np.argsort(-q)
        k = np.flatnonzero(o["row"] == i)
        xb = tr["x_before"][i]
        objs = " ".join(f"[{t[5]:.0f}-{t[6]:.0f}({t[5]-xb:+.0f}) r{t[2]}-{t[3]} n{t[4]}]" for t in merged(o, k) if t[4] >= 5)
        st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
        print(f"s{tr['step'][i]:4d} x{xb:5d} {short(tr['action'][i]):3s}{'*' if tr['random'][i] else ' '} "
              f"ft{z['mario_row_bottom'][i]:3d}{st}{'J' if z['can_jump'][i] else ' '} ar{z['a_run'][i]:2d} aP{z['a_pref'][i]:+6.2f} "
              f"q{q.max():6.1f} {short(od[0])}/{short(od[1])} gap{q[od[0]]-q[od[1]]:5.2f} | {objs}")
