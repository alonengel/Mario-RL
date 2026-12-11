"""Conv features that separate 'Mario on the ground' from 'Mario in the air' near pit 1 (typical camera games)."""
import numpy as np
from mario_y import mario_bottom
call = "002"
z = np.load(f"<packet>/work/feats_{call}.npz"); idx, Fm = z["idx"], z["feats"]
t = np.load(f"<packet>/log/calls/{call}/trace.npz")
x = t["x_before"][idx]; ep = t["episode"][idx]; pic = t["picture"][idx]
gl = np.array([(lambda c: int(c[0]) if c.size else -1)(np.flatnonzero((np.abs(p[75:84].astype(int) - 137) <= 2).all(0))) for p in pic])
k = gl + (x - 1000) / 3.05
zone = (x >= 1000) & (x <= 1100) & (gl >= 0)
typical = zone & (k < 75.5)                     # camera group where Mario sits at cols ~38-44
bot = np.array([mario_bottom(p) for p in pic])
ground = typical & (bot >= 70)
air = typical & (bot >= 0) & (bot <= 63)
print("typical-camera decisions near pit 1:", typical.sum(), " ground", ground.sum(), " air", air.sum())
mg, ma = Fm[ground].mean(0), Fm[air].mean(0)
sd = Fm[zone].std(0) + 1e-3
for name, sc in (("AIR > ground", (ma - mg) / sd), ("GROUND > air", (mg - ma) / sd)):
    print(name)
    for f in np.argsort(-sc)[:8]:
        print(f"   c{f//49}({(f%49)//7},{f%7})  air {ma[f]:.2f} [p10 {np.percentile(Fm[air,f],10):.2f}]  ground {mg[f]:.2f} [p90 {np.percentile(Fm[ground,f],90):.2f}]")
