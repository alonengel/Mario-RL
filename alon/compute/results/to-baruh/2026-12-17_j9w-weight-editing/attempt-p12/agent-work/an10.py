import numpy as np, sys
t = np.load("log/calls/000/trace.npz"); L = np.load("work/loc_000.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]; q = t["q"].astype(float); H = t["hidden"].astype(np.float32)
js, jrow, ws, wrow = L["js"], L["jrow"], L["ws"], L["wrow"]
ok = js >= 0.75
same = (ep[1:] == ep[:-1]) & (st[1:] == st[:-1] + 1)
dv = np.full(len(ep), np.nan)
idx = np.flatnonzero(same & ok[1:] & ok[:-1]) + 1
dv[idx] = jrow[idx] - jrow[idx - 1]
fall = dv >= 2; rise = dv <= -2
ground = (ws >= 0.8) & (ws > js + 0.1)
print("n fall", fall.sum(), "rise", rise.sum(), "ground", ground.sum(), "| hidden active frac", (H > 0).mean())
print("units never active:", np.flatnonzero((H > 0).mean(0) == 0))
print("units active <0.5%:", np.flatnonzero((H > 0).mean(0) < 0.005))
def auc(pos, neg):
    # rank-based AUC per unit
    Xp, Xn = H[pos], H[neg]
    allv = np.concatenate([Xp, Xn]); ranks = allv.argsort(0).argsort(0).astype(float)
    return (ranks[:len(Xp)].sum(0) - len(Xp) * (len(Xp) - 1) / 2) / (len(Xp) * len(Xn))
A1 = auc(fall, rise); A2 = auc(fall, ground | rise)
o = np.argsort(-A1)[:12]
print("best units fall vs rise (AUC, mean fall, mean rise, mean ground):")
for u in o: print(f"  u{u:3d} auc {A1[u]:.3f} auc_vs_rest {A2[u]:.3f} fall {H[fall, u].mean():.2f} rise {H[rise, u].mean():.2f} ground {H[ground, u].mean():.2f}")
o = np.argsort(A1)[:8]
print("best units rise vs fall:")
for u in o: print(f"  u{u:3d} auc {A1[u]:.3f} fall {H[fall, u].mean():.2f} rise {H[rise, u].mean():.2f} ground {H[ground, u].mean():.2f}")
