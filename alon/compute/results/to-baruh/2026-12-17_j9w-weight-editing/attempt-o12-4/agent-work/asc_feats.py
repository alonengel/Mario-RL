"""Is there a single conv feature or hidden unit that separates 'ascending' from other normal-play states?"""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = [2, 4, 5, 7, 9]
Fe = np.concatenate([np.load("work/feats_000.npy"), np.load("work/feats_001.npy")])
lab = np.load("work/labels_all.npz")
asc, desc, air = lab["asc"], lab["desc"], lab["air"]
acts, mqs, Hs = [], [], []
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    acts.append(t["action"]); mqs.append(t["q"].max(1)); Hs.append(t["hidden"].astype(np.float32))
act, mq, H = np.concatenate(acts), np.concatenate(mqs), np.concatenate(Hs)
other = (~air) & (mq > 20)
print("ascending n=%d (greedy non-A while ascending: %.0f%%)  descending n=%d  ground/other n=%d" % (
    asc.sum(), (~np.isin(act[asc], A)).mean() * 100, desc.sum(), other.sum()))
na = act[asc & ~np.isin(act, A)]
print("non-A actions chosen while ascending:", {names[a]: int(c) for a, c in zip(*np.unique(na, return_counts=True))})
best = []
for j in range(Fe.shape[1]):
    a = Fe[asc, j]
    if a.mean() < 0.3:
        continue
    b = np.concatenate([Fe[desc, j], Fe[other, j]])
    best.append((np.percentile(a, 25) - np.percentile(b, 95), j, a.mean(), np.percentile(a, 25), b.mean(), np.percentile(b, 95)))
best.sort(reverse=True)
print("best conv features (asc p25 - others p95):")
for r in best[:6]:
    j = r[1]
    print("  feat %4d (ch %2d row %d col %d) asc mean %.2f p25 %.2f | others mean %.2f p95 %.2f | sep %.2f" % (
        j, j // 49, (j % 49) // 7, j % 7, r[2], r[3], r[4], r[5], r[0]))
