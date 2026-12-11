import numpy as np, json
t = dict(np.load("log/calls/003/trace.npz")); feet = np.load("work/feet_003.npy")
ep = t["episode"]; x = t["x_before"]; a = t["action"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; rnd = t["random"]
same = np.r_[False, ep[1:] == ep[:-1]]
blocked = same & np.r_[False, x[1:] == x[:-1]]
air = feet <= 67; gnd = feet >= 70
print("total decisions", len(dq))
for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 1.0)):
    m = (dq > lo) & (dq <= hi) & ~rnd
    print(f"dq in ({lo},{hi}]: {m.sum()} decisions; blocked {np.sum(m & blocked)}, ground {np.sum(m & gnd & ~blocked)}, air {np.sum(m & air)}")
# in-air rising decisions: how many have dq in (0, 0.5]
f1 = np.r_[np.nan, feet[:-1]]
rising = same & (feet <= f1 - 2) & (feet <= 67)
print("rising decisions:", rising.sum(), " with dq<=0:", np.sum(rising & (dq <= 0)), " dq in (0,0.5]:", np.sum(rising & (dq > 0) & (dq <= 0.5)), " dq in (0.5,1]:", np.sum(rising & (dq > 0.5) & (dq <= 1)))
