import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/002/trace.npz"); zf = np.load("work/feats_002.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
ep = t["episode"]; x = t["x_before"]; P = t["picture"]; H = t["hidden"]; q = t["q"]
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0); c = np.flatnonzero(sky); return int(c[0]) if c.size else -1
for e in (0, 1):
    m = np.flatnonzero((ep == e) & (x >= 2330) & (x <= 2475))
    seen = set(); out = []
    for i in m:
        if x[i] in seen: continue
        seen.add(x[i]); pl = pit_left(P[i])
        mc = pl - (2448 - x[i]) / (256/84) if pl >= 0 else float("nan")
        out.append(f"{x[i]}:p{pl}/mc{mc:.1f}/u0={H[i,0]:.2f}/u1={H[i,1]:.2f}/c40[{f[i,40,6,4]:.1f},{f[i,40,6,5]:.1f},{f[i,40,6,6]:.1f}]")
    print("ep", e, " ".join(out))
