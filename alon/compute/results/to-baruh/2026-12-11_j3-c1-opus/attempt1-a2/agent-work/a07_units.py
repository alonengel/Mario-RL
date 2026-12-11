import numpy as np
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); q = t["q"]; dq = q[:, 1] - q[:, 0]
d = w["9.weight"][1] - w["9.weight"][0]; db = w["9.bias"][1] - w["9.bias"][0]
# check reconstruction of dq from hidden
rec = H @ d + db
print("dq reconstruction max err", np.abs(rec - dq).max())
active = (H > 0).mean(0)
print("dead units (never active):", int((active == 0).sum()), " active <1%:", int((active < 0.01).sum()), " always active:", int((active == 1).sum()))
contrib = H * d  # per-decision contribution
mc = np.abs(contrib).mean(0)
order = np.argsort(mc)[::-1]
print("total mean |contrib| sum:", mc.sum())
print("top 30 units by mean |contribution to dq|:")
for h in order[:30]:
    print(f"  unit {h:3d}: d={d[h]:+.3f} active {active[h]*100:5.1f}%  mean act {H[:,h].mean():.3f} max act {H[:,h].max():.2f}  mean|contrib| {mc[h]:.3f}  mean contrib {contrib[:,h].mean():+.3f}")
print("cumulative share of top 10/20/40/80:", [round(mc[order[:k]].sum()/mc.sum(),3) for k in (10,20,40,80)])
