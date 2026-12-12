import numpy as np
t = np.load("log/calls/002/trace.npz")
ep = t["episode"]; x = t["x_before"]; P = t["picture"]; q = t["q"]; a = t["action"]
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0); c = np.flatnonzero(sky); return int(c[0]) if c.size else -1
print("ep: stall decisions at pipe1(~434) pipe2(~594) pipe3(~722) pipe4(~898) | implied mario col near pit1 | max_x")
for e in range(30):
    m = ep == e
    xs = x[m]
    st = [int(((xs >= lo) & (xs <= hi)).sum()) for lo, hi in ((425, 437), (585, 597), (714, 725), (890, 900))]
    k = np.flatnonzero(m & (x >= 1030) & (x <= 1060))
    mc = [pit_left(P[i]) - (1104 - x[i]) / (256/84) for i in k if pit_left(P[i]) >= 0]
    print(f"ep{e:2d}: stalls {st}  mc {np.mean(mc) if mc else float('nan'):.1f}  max {xs.max()}")
