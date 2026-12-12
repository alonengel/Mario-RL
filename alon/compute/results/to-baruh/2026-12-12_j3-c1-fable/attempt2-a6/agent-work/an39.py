import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/002/trace.npz")
H = t["hidden"].astype(np.float32); x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; ep = t["episode"]
w = dict(np.load("log/steps/02/network.npz")); d = w["9.weight"][1] - w["9.weight"][0]
C = H * d
big = [376, 375, 205, 448, 416, 398, 362, 196, 5, 485, 374, 442, 483, 290, 489, 122, 277, 342, 172, 170, 244, 13, 67]
for lo, hi in ((223, 243), (244, 250), (251, 257), (258, 264), (265, 271), (272, 285), (286, 300)):
    m = (x >= lo) & (x <= hi)
    c = C[m].mean(0)
    order = sorted(big, key=lambda u: -abs(c[u]))[:6]
    print(f"x {lo}-{hi}: n {m.sum()} dq mean {dq[m].mean():+.2f} [10%,50%,90%] {np.percentile(dq[m], [10, 50, 90])} press {np.mean(dq[m] > 0):.2f} | " + "  ".join(f"u{u}:{c[u]:+.2f}" for u in order) + f" | value-sum {C[m][:, [u for u in range(512) if abs(d[u]) < 0.3]].sum(1).mean():+.2f}")
print("eps 17 and 26, per decision: x dq  u376 u205 u290 u483 u442 u172 u122")
for e in (17, 26, 1, 3):
    for i in np.flatnonzero((ep == e) & (x >= 238) & (x <= 292)):
        print(f"  ep{e} x{x[i]} dq{dq[i]:+.2f} | " + " ".join(f"{C[i, u]:+.2f}" for u in (376, 205, 290, 483, 442, 172, 122)))
