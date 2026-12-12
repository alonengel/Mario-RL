import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/002/trace.npz"); zf = np.load("work/feats_002.npz")
F = zf["f"]; valid = zf["valid"]
ep = t["episode"]; x = t["x_before"]; P = t["picture"].astype(np.int32); a = t["action"]
h = np.load("work/h_002.npy")
# walking on flat ground: h==0 now and in the 2 previous decisions, x advancing 6..8 px each decision
n = len(x); walk = np.zeros(n, bool)
for i in range(3, n):
    if ep[i] == ep[i-3] and all(h[j] == 0 for j in (i-2, i-1, i)) and all(6 <= x[j] - x[j-1] <= 8 for j in (i-2, i-1, i)):
        walk[i] = True
walk &= valid
print("walking frames:", walk.sum())
# Mario sprite crop signature: rows 66..71, cols (unknown) -> use the 6x10 crop at cols 37..47 minus sky; cluster by simple hash of sign pattern
idx = np.flatnonzero(walk)
crops = P[idx][:, 65:72, 36:50]
# look at variability of crop across consecutive walking decisions: print few sequences
runs = []
start = None
for k in range(len(idx)):
    if k > 0 and idx[k] == idx[k-1] + 1: continue
    runs.append(k)
print("number of runs", len(runs))
# print crop rows 66..71 for 6 consecutive walking decisions of the longest run
best = max(range(len(runs)), key=lambda r: (runs[r+1] if r+1 < len(runs) else len(idx)) - runs[r])
s = runs[best]; e_ = runs[best+1] if best+1 < len(runs) else len(idx)
print("longest run length", e_ - s, "x from", x[idx[s]], "to", x[idx[e_-1]], "ep", ep[idx[s]])
for k in range(s, min(s + 7, e_)):
    i = idx[k]
    c = np.flatnonzero((np.abs(P[i][66:71, 30:56] - 137) > 6).any(0)) + 30
    print(f" x{x[i]} cols with non-sky in rows 66-70: {c.min() if c.size else -1}..{c.max() if c.size else -1}")
    for r in range(65, 72): print("   " + " ".join(f"{v:3d}" for v in P[i][r, 36:50]))
