"""Goomba-distance features that are consistent across several level locations (not landmark confounds)."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from goomba import nearest_goomba
locs = {"g1": (150, 330), "p23": (615, 700), "p34": (750, 860), "g1500": (1440, 1560), "g1800": (1760, 2100)}
F, G, L = [], [], []
for call in ("000", "001", "002", "003"):
    z = np.load(f"<packet>/work/feats_{call}.npz"); idx, Fm = z["idx"], z["feats"]
    t = np.load(f"<packet>/log/calls/{call}/trace.npz"); pic = t["picture"][idx]; x = t["x_before"][idx]
    gl = np.array([(lambda c: int(c[0]) if c.size else -1)(np.flatnonzero((np.abs(p[75:84].astype(int) - 137) <= 2).all(0))) for p in pic])
    for name, (lo, hi) in locs.items():
        m = np.flatnonzero((x >= lo) & (x <= hi) & (gl < 0))
        gc = np.array([nearest_goomba(pic[i], 44) for i in m])
        F.append(Fm[m]); G.append(gc); L += [name] * len(m)
F = np.concatenate(F); G = np.concatenate(G); L = np.array(L)
bands = [(44, 52), (52, 60), (60, 68), (68, 76)]
for b in bands:
    inb = (G >= b[0]) & (G < b[1])
    # per location: mean in band minus mean when goomba is elsewhere/absent at the SAME location
    per = []
    for name in locs:
        a = inb & (L == name); o = ~inb & (L == name)
        if a.sum() < 8 or o.sum() < 8:
            continue
        per.append(F[a].mean(0) - F[o].mean(0))
    per = np.array(per)
    score = per.min(0)           # must be higher in the band at every location
    o = np.argsort(-score)[:6]
    print(f"goomba cols {b[0]}-{b[1]-1}: locations used {len(per)}  " + "  ".join(
        f"c{f//49}({(f%49)//7},{f%7}) min+{score[f]:.2f} band {F[inb,f].mean():.2f} no-goomba {F[G<0,f].mean():.2f}" for f in o))
