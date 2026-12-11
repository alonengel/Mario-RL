import numpy as np
t = dict(np.load("log/calls/000/trace.npz"))
ep = t["episode"]; x = t["x_before"]; a = t["action"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; rnd = t["random"]
feet = np.load("work/feet_000.npy")
same = np.r_[False, ep[1:] == ep[:-1]]
prev_a = np.r_[0, a[:-1]]
# network-chosen takeoff attempts: action 1 after action 0, not random, Mario on ground
take = same & (a == 1) & (prev_a == 0) & ~rnd & (feet >= 69)
print("network takeoffs on ground:", take.sum())
bins = [0, 0.25, 0.5, 1, 2, 5, 100]
h, _ = np.histogram(dq[take], bins=bins)
print("dq at takeoff histogram:", list(zip(bins[:-1], h)))
# how long was A held after these takeoffs (consecutive 1s)?
lens = []
for i in np.flatnonzero(take):
    k = i; L = 0
    while k < len(a) and ep[k] == ep[i] and a[k] == 1: L += 1; k += 1
    lens.append(L)
lens = np.array(lens)
for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 1), (1, 2), (2, 100)):
    m = (dq[take] >= lo) & (dq[take] < hi)
    print(f"  dq in [{lo},{hi}): n={m.sum():3d}, hold length mean {lens[m].mean():.1f}, frac hold<=2: {np.mean(lens[m]<=2):.2f}")
