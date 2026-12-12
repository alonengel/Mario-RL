import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/000/trace.npz"); z = np.load("work/feats_000.npz")
f = z["f"].reshape(-1, 64, 7, 7); valid = z["valid"]
x = t["x_before"]; ep = t["episode"]; P = t["picture"]; st = t["step"]
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0)
    c = np.flatnonzero(sky)
    return int(c[0]) if c.size else -1
m = np.flatnonzero(valid & (x >= 1000) & (x <= 1100))
pc = np.array([pit_left(P[i]) for i in m])
ok = pc >= 0
mc = pc[ok] - (1104 - x[m][ok]) / (256/84)
print("implied mario col: mean %.2f std %.2f min %.2f max %.2f" % (mc.mean(), mc.std(), mc.min(), mc.max()))
print("hist", np.histogram(mc, bins=np.arange(33, 44, 1)))
# does it depend on episode? 
for e in np.unique(ep[m]):
    k = ok & (ep[m] == e)
    if k.any(): print(e, "mc %.1f..%.1f" % ((pc[k] - (1104 - x[m][k])/(256/84)).min(), (pc[k] - (1104 - x[m][k])/(256/84)).max()), end=" | ")
print()
# u vs pit col
u = f[:, 40, 6, 6] - f[:, 40, 6, 5]
print("u40 by pit_left col:")
for c in range(50, 84):
    k = pc == c
    if k.any(): print(f"  pitcol {c}: n{k.sum()} u mean {u[m][k].mean():+.2f} min {u[m][k].min():+.2f} max {u[m][k].max():+.2f}  c6 {f[m][k][:,40,6,6].mean():.2f} c5 {f[m][k][:,40,6,5].mean():.2f}")
