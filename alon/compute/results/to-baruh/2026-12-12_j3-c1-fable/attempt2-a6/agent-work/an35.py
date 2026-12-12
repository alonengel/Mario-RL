import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/002/trace.npz")
H = t["hidden"].astype(np.float32); x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
w = dict(np.load("log/steps/02/network.npz")); d = w["9.weight"][1] - w["9.weight"][0]
C = H * d
allmean = C.mean(0)
sets = {"koopa 1630-1660": (1630, 1660), "g1500 1476-1500": (1476, 1500), "g2000 1985-2010": (1985, 2010), "g1 244-262": (244, 262), "g9/10 1740-1780": (1740, 1780), "after pipe2 660-680": (660, 680)}
for name, (lo, hi) in sets.items():
    m = (x >= lo) & (x <= hi)
    c = C[m].mean(0)
    top = np.argsort(-c)[:7]; bot = np.argsort(c)[:5]
    print(f"{name}: n {m.sum()} mean dq {dq[m].mean():+.2f}")
    print("   + " + "  ".join(f"u{u}({d[u]:+.2f}):{c[u]:+.2f}" for u in top))
    print("   - " + "  ".join(f"u{u}({d[u]:+.2f}):{c[u]:+.2f}" for u in bot))
    small = np.abs(d) < 0.3
    print(f"   sum over small-diff 'value' units: {C[m][:, small].sum(1).mean():+.2f} (std {C[m][:, small].sum(1).std():.2f});  big-diff units: {C[m][:, ~small].sum(1).mean():+.2f} (std {C[m][:, ~small].sum(1).std():.2f})")
small = np.abs(d) < 0.3
print("overall: small-diff sum mean %.2f std %.2f | big-diff sum mean %.2f std %.2f" % (C[:, small].sum(1).mean(), C[:, small].sum(1).std(), C[:, ~small].sum(1).mean(), C[:, ~small].sum(1).std()))
