import numpy as np, sys
call = sys.argv[1]; lo, hi = int(sys.argv[2]), int(sys.argv[3]); eps = [int(v) for v in sys.argv[4].split(",")]
t = np.load(f"log/calls/{call}/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]; P = t["picture"]
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0); c = np.flatnonzero(sky); return int(c[0]) if c.size else -1
for e in eps:
    m = np.flatnonzero((ep == e) & (x >= lo) & (x <= hi))
    out = []; last = None; rep = 0; dqs = []
    for i in m:
        act = ("J" if a[i] else "o") if r[i] else str(a[i])
        if x[i] == last:
            rep += 1; dqs.append(q[i,1]-q[i,0]); acts += act; continue
        if rep: out.append(f"[+{rep} same x: dq {min(dqs):+.1f}..{max(dqs):+.1f} acts {acts[-12:]}]"); rep = 0
        dqs = []; acts = ""
        out.append(f"{x[i]}/p{pit_left(P[i])}/{q[i,1]-q[i,0]:+.1f}/{act}")
        last = x[i]
    if rep: out.append(f"[+{rep} same x: dq {min(dqs):+.1f}..{max(dqs):+.1f} acts {acts[-12:]}]")
    print(f"ep{e}: " + " ".join(out))
