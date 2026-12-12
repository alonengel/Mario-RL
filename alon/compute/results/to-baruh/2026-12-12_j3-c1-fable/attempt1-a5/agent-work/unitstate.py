"""Which hidden units tell falling from rising / walking?  python work/unitstate.py CALL"""
import sys
import numpy as np
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
S = np.load(f"work/state_{call}.npz")
w = dict(np.load(f"log/calls/{call}/weights.npz"))
d9 = w["9.weight"][1] - w["9.weight"][0]
H = t["hidden"].astype(np.float32)
q = t["q"]; dq = q[:, 1] - q[:, 0]
fall, rise, apex, walk = S["fall"], S["rise"], S["apex"], S["walk"]
print("mean dq: fall %.2f rise %.2f apex %.2f walk %.2f" % (dq[fall].mean(), dq[rise].mean(), dq[apex].mean(), dq[walk].mean()))
print("frac dq>0: fall %.2f rise %.2f apex %.2f walk %.2f" % ((dq[fall] > 0).mean(), (dq[rise] > 0).mean(), (dq[apex] > 0).mean(), (dq[walk] > 0).mean()))
live = np.flatnonzero((H > 0).mean(0) > 0.005)
mf, mr, ma, mw = H[fall].mean(0), H[rise].mean(0), H[apex].mean(0), H[walk].mean(0)
sd = H.std(0) + 1e-3
af = (H[fall] > 0.05).mean(0); ar = (H[rise] > 0.05).mean(0); aa = (H[apex] > 0.05).mean(0); aw = (H[walk] > 0.05).mean(0)
for name, sc in (("FALL vs others", (mf - np.maximum(np.maximum(mr, ma), mw)) / sd), ("RISE vs others", (mr - np.maximum(np.maximum(mf, ma), mw)) / sd),
                 ("WALK vs air", (mw - np.maximum(np.maximum(mf, ma), mr)) / sd), ("AIR (min of fall,rise,apex) vs walk", (np.minimum(np.minimum(mf, ma), mr) - mw) / sd)):
    print(name)
    print("  unit   d9    mean: fall  rise  apex  walk | active: fall rise apex walk")
    for u in live[np.argsort(-sc[live])[:10]]:
        print(f"  {u:4d} {d9[u]:6.2f}      {mf[u]:5.2f} {mr[u]:5.2f} {ma[u]:5.2f} {mw[u]:5.2f} |        {af[u]:.2f} {ar[u]:.2f} {aa[u]:.2f} {aw[u]:.2f}")
