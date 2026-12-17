"""For every episode of traces 000-002, list the decisions of the pipe-3 region (x 640..745 until x>745) and the pipe-4
region (x 840..925 until x>925): one line per decision with the signals relevant to a scroll-clock design.
Writes approaches_CCC.txt."""
import numpy as np

from common import ME, SHORT, load_call

REG = {"P3": (640, 745), "P4": (840, 925)}
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    T = np.load(ME / f"table_{c:03d}.npz")
    ep, st, x, act, rnd = d["episode"], d["step"], d["x_before"], d["action"], d["random"]
    qc, zc, hc = T["qc"], T["zc"], T["hc"]
    out = []
    for e in np.unique(ep):
        rows = np.flatnonzero(ep == e)
        for name, (lo, hi) in REG.items():
            sel = [k for k, i in enumerate(rows) if lo <= x[i] <= hi]
            if not sel:
                continue
            # stop the segment once x went beyond hi (passed) -- keep stuck stretches but cap at 60 lines
            seg = []
            for k in range(sel[0], len(rows)):
                i = rows[k]
                if x[i] > hi:
                    break
                seg.append(k)
            out.append(f"=== call {c} ep {e} {name}: {len(seg)} decisions, steps {st[rows[seg[0]]]}-{st[rows[seg[-1]]]}"
                       f", episode max x {x[rows].max()}")
            out.append(" step    x  dx act   hgt  scr   S3  f2392  z349  h177 | cur  RAB-RB  RAB-best'  maxQ")
            for k in seg[:70]:
                i = rows[k]
                dx = x[rows[k + 1]] - x[i] if k + 1 < len(rows) else 0
                g = qc[i].argmax()
                q = qc[i]
                other = np.delete(q, 4).max()
                out.append(f"{st[i]:5d} {x[i]:4d} {dx:3d} {SHORT[act[i]]:4s}{'*' if rnd[i] else ' '}{T['height'][i]:4.0f} "
                           f"{T['scroll'][i]:4.0f} {T['S3'][i]:5.1f} {T['f2392'][i]:5.1f} {zc[i, 349]:6.1f} {hc[i, 177]:5.1f} | "
                           f"{SHORT[g]:4s} {q[4] - q[3]:6.2f} {q[4] - other:7.2f} {q.max():6.1f}")
            if len(seg) > 70:
                out.append(f"   ... {len(seg) - 70} more decisions")
    (ME / f"approaches_{c:03d}.txt").write_text("\n".join(out) + "\n")
    print(c, len(out))
