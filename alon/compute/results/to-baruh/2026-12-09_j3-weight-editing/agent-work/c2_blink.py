"""The blinking coin icon in the HUD: where is it, what is its period (in decisions)? Reads pictures only."""
import numpy as np

t = np.load("log/calls/000/trace.npz")
ep, pics, st = t["episode"], t["picture"], t["step"]
m = np.flatnonzero(ep == 12)          # an episode with a long stuck period
P = pics[m].astype(np.int16)
sd = P[:, :16, :].std(axis=0)         # HUD rows: which pixels change over time?
r, c = np.unravel_index(np.argsort(-sd.ravel())[:12], sd.shape)
print("HUD pixels that vary most over the episode (row, col, std):", [(int(a), int(b), round(float(sd[a, b]), 1)) for a, b in zip(r, c)])
r0, c0 = int(r[0]), int(c[0])
print(f"value of pixel ({r0},{c0}) per decision, steps {st[m[0]]}..:")
v = P[:, r0, c0]
for i in range(0, min(len(v), 130), 26):
    print("  step %4d: " % st[m[i]] + " ".join(f"{a:3d}" for a in v[i:i + 26]))
# time digits (right part of the HUD)
sd2 = sd.copy()
sd2[:, :60] = 0
r, c = np.unravel_index(np.argsort(-sd2.ravel())[:6], sd.shape)
print("most varying HUD pixels right of column 60 (the clock):", [(int(a), int(b), round(float(sd[a, b]), 1)) for a, b in zip(r, c)])
