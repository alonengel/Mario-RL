"""Per-decision dump of one game in the pipe zone: Mario state (state table) + detected moving objects.
Object format: [lx-rx(+d) rTOP-BOTTOM nPIX], level x, (+d) = object left edge minus Mario's x, picture rows.
Fragments of one frame are merged (columns overlap +-1 and rows within 3).
Usage: python work/analysis/gap23/g02_dump.py CALL EP [XLO XHI]   (default x window 500-780)"""
import sys
import numpy as np
from g23lib import load, HERE, SHORT, vstate


def merged(o, k):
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


def objs_of(o, i, minpx=5):
    k = np.flatnonzero(o["row"] == i)
    return [t for t in merged(o, k) if t[4] >= minpx]


if __name__ == "__main__":
    call, e = int(sys.argv[1]), int(sys.argv[2])
    xlo = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    xhi = int(sys.argv[4]) if len(sys.argv) > 4 else 780
    res, tr, z = load(call)
    o = dict(np.load(HERE / f"objs_{call:03d}.npz"))
    print(res["episodes"][e])
    m = np.flatnonzero(tr["episode"] == e)
    xb_all = tr["x_before"][m]
    sel = m[(xb_all >= xlo) & (xb_all <= xhi)]
    if len(sel) == 0:
        sys.exit("no rows in the window")
    for i in range(sel[0], sel[-1] + 1):
        q = tr["q"][i]
        od = np.argsort(-q)
        xb = tr["x_before"][i]
        objs = " ".join(f"[{t[5]:.0f}-{t[6]:.0f}({t[5]-xb:+.0f}) r{t[2]}-{t[3]} n{t[4]}]" for t in objs_of(o, i))
        dx = z["dx"][i]
        print(f"s{tr['step'][i]:4d} x{xb:5d} dx{dx:+5.1f} {SHORT[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} "
              f"ft{z['mario_row_bottom'][i]:3d}{vstate(z, i)}{'J' if z['can_jump'][i] else ' '} ar{z['a_run'][i]:2d} "
              f"aP{z['a_pref'][i]:+6.2f} q{q.max():6.1f} {SHORT[od[0]]}/{SHORT[od[1]]} gap{q[od[0]]-q[od[1]]:5.2f} | {objs}")
