import numpy as np
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); d = w["9.weight"][1] - w["9.weight"][0]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]
feet = np.load("work/feet_000.npy")
air = feet <= 67
# in-air near pit 1, x 1060-1100, split dip (dq<0.8) vs high (dq>2)
sel = air & (x >= 1060) & (x <= 1100)
dip = sel & (dq < 0.8); high = sel & (dq > 2.0)
print("n dip", dip.sum(), "n high", high.sum())
for i in np.flatnonzero(dip):
    print(f"  dip: ep {ep[i]} x {x[i]} dq {dq[i]:+.2f} feet {feet[i]:.0f} prevfeet {feet[i-1]:.0f}")
C = H * d
diff = C[dip].mean(0) - C[high].mean(0)
o = np.argsort(diff)
print("units most responsible for the dip (contrib dip - high):")
for u in o[:12]:
    print(f"  {u:3d} d={d[u]:+.2f} act dip {H[dip,u].mean():.2f} high {H[high,u].mean():.2f}  contrib diff {diff[u]:+.2f}")
print("units opposing:", [(int(u), round(float(diff[u]),2)) for u in o[::-1][:6]])
