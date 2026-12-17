import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
A = [2, 4, 5, 7, 9]; N = [0, 1, 3, 6, 8, 10, 11]
prefA = q[:, A].max(1) - q[:, N].max(1)
p43 = q[:, 4] - q[:, 3]; p21 = q[:, 2] - q[:, 1]
maxq = q.max(1)
hasA = np.isin(act, A)
for lo, hi in [(-100, 5), (5, 50), (50, 200)]:
    m = (maxq >= lo) & (maxq < hi)
    print(f"maxQ [{lo},{hi}) n={m.sum()} prefA pct10/25/50/75/90:", np.round(np.percentile(prefA[m], [10, 25, 50, 75, 90]), 2))
    mg = m & (prefA > 0)
    print("   among A-greedy: prefA pct10/25/50/75/90:", np.round(np.percentile(prefA[mg], [10, 25, 50, 75, 90]), 2))
    for D in [0.5, 1, 2, 3, 5]:
        print(f"   delta {D}: fraction of A-greedy decisions that would flip to non-A: {(prefA[mg] < D).mean():.2f}")
