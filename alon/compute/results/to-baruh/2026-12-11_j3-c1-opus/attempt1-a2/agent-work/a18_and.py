import numpy as np, sys
t = dict(np.load("log/calls/000/trace.npz"))
PRE = np.load("work/pre_000.npy"); idx = np.load("work/pre_idx_000.npy")
x = t["x_before"][idx]; feet = np.load("work/feet_000.npy")[idx]
ground = feet >= 70; air = feet <= 67
k = float(sys.argv[1]); th = float(sys.argv[2])
v = PRE[:, 159] + k * PRE[:, 483] - th
N = np.maximum(v, 0)
def show(name, c):
    if c.sum() == 0: return
    print(f"{name:28s} n={c.sum():4d}  frac>0 {np.mean(N[c]>0):.2f}  mean {N[c].mean():.2f}  p90 {np.percentile(N[c],90):.2f} max {N[c].max():.2f}")
show("gnd pit1 1001-1022", ground & (x >= 1001) & (x <= 1022))
show("gnd pit1 1023-1035", ground & (x >= 1023) & (x <= 1035))
show("gnd pit1 1036-1046", ground & (x >= 1036) & (x <= 1046))
show("gnd pit1 1047-1060", ground & (x >= 1047) & (x <= 1060))
show("gnd pit1 1061-1105", ground & (x >= 1061) & (x <= 1105))
show("air pit1 1020-1110", air & (x >= 1020) & (x <= 1110))
show("gnd pit2 1290-1310", ground & (x >= 1290) & (x <= 1310))
show("gnd pit2 1311-1325", ground & (x >= 1311) & (x <= 1325))
show("gnd pit2 1326-1340", ground & (x >= 1326) & (x <= 1340))
show("air pit2 1320-1410", air & (x >= 1320) & (x <= 1410))
for lo, hi in ((0, 300), (300, 450), (450, 600), (600, 750), (750, 900), (900, 990), (1110, 1280), (1410, 1700), (1700, 3200)):
    show(f"gnd {lo}-{hi}", ground & (x >= lo) & (x < hi))
    show(f"air {lo}-{hi}", air & (x >= lo) & (x < hi))
