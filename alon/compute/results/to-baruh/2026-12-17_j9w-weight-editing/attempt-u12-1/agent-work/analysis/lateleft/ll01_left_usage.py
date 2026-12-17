"""Where are greedy left actions chosen? Per call and x zone: rows, greedy-left rows (recorded network; and the
step-2 network on the same observations), air/ground, which left action, lead of the left action over the best
non-left action, and the best non-left replacement.
Usage: python work/analysis/lateleft/ll01_left_usage.py"""
import numpy as np
from lllib import load, ZONES, zone_of, LEFT, NONLEFT, NAMES, left_lead, HOLDS_A

for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, rows, q2 = d["tr"], d["z"], d["rows"], d["q2"]
    rnd = tr["random"][rows]
    xb = tr["x_before"][rows]
    zone = zone_of(xb)
    qrec = tr["q"][rows]
    og = z["on_ground"][rows].astype(bool)
    air = z["airborne"][rows].astype(bool)
    playing = qrec.max(1) >= 5
    print(f"\n=== call {call} ({d['res']['kind']}, score {d['res']['score']}): valid rows {len(rows)}, "
          f"non-random {int((~rnd).sum())}, playing (recorded max Q >= 5) {int(playing.sum())}")
    for label, q in (("recorded network", qrec), ("step-2 network", q2)):
        if call == 2 and label == "step-2 network":
            continue
        g = q.argmax(1)
        lead = left_lead(q)
        gl = np.isin(g, LEFT) & ~rnd
        bestnl = np.array(NONLEFT)[q[:, NONLEFT].argmax(1)]
        print(f"-- {label}: greedy-left non-random rows {int(gl.sum())}")
        print(f"   {'zone':8s} {'rows':>5s} {'left':>5s} {'%':>5s} {'air':>4s} {'gnd':>4s} {'?':>3s} | "
              f"{'L':>3s} {'LA':>3s} {'LB':>3s} {'LAB':>3s} | lead p50 p90 max | repl: holdsA / top")
        for zi, (zn, lo, hi) in enumerate(ZONES):
            m = (zone == zi) & ~rnd
            if not m.any():
                continue
            l = m & gl
            n = int(l.sum())
            s = (f"   {zn:8s} {int(m.sum()):5d} {n:5d} {100 * n / max(1, m.sum()):5.1f} {int((l & air).sum()):4d} "
                 f"{int((l & og).sum()):4d} {int((l & ~air & ~og).sum()):3d} | "
                 + " ".join(f"{int((l & (g == a)).sum()):3d}" for a in LEFT))
            if n:
                qs = np.quantile(lead[l], [0.5, 0.9])
                rep = {}
                for a in bestnl[l]:
                    rep[NAMES[a]] = rep.get(NAMES[a], 0) + 1
                top = sorted(rep.items(), key=lambda t: -t[1])[:3]
                s += (f" | {qs[0]:5.2f} {qs[1]:5.2f} {lead[l].max():5.2f} | {int(HOLDS_A[bestnl[l]].sum())}/{n} "
                      + ",".join(f"{k}:{v}" for k, v in top))
            print(s)
