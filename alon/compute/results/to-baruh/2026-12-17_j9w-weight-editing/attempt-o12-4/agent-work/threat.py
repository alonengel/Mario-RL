"""In stuck-at-pipe-3 sequences that end in death, which units change steadily with the time left before death?"""
import json
import numpy as np

w1 = dict(np.load("work/step1.npz"))
t = np.load("log/calls/001/trace.npz")
res = json.load(open("log/calls/001/result.json"))
Fe = np.load("work/feats_001.npy")
ep, st, xb, act = t["episode"], t["step"], t["x_before"], t["action"]
H = np.maximum(Fe @ w1["7.weight"].T + w1["7.bias"], 0)
live = list(np.load("work/live_units.npy"))
rows = []
for e in range(30):
    r = res["episodes"][e]
    if r["end"] != "died" or not (715 <= r["max_x"] <= 725):
        continue
    idx = np.flatnonzero((ep == e) & (xb >= 719) & (xb <= 723))
    if len(idx) < 4:
        continue
    L = r["length"]
    for i in idx:
        rows.append((e, L - st[i], H[i]))
    print("ep %d: stuck decisions %d, died at step %d" % (e, len(idx), L))
ttd = np.array([r[1] for r in rows])
Hm = np.array([r[2] for r in rows])
print("decisions:", len(rows))
cor = []
for k in live + [177]:
    if Hm[:, k].std() < 0.3:
        continue
    c = np.corrcoef(Hm[:, k], ttd)[0, 1]
    cor.append((c, k))
cor.sort()
print("most negatively correlated with time-to-death (= grows as death nears):")
for c, k in cor[:8]:
    near = Hm[ttd <= 2, k].mean(); far = Hm[ttd >= 6, k].mean()
    print("  unit %3d r=%.2f  mean when <=2 decisions left %.2f, when >=6 left %.2f" % (k, c, near, far))
print("most positively correlated:")
for c, k in cor[-5:]:
    near = Hm[ttd <= 2, k].mean(); far = Hm[ttd >= 6, k].mean()
    print("  unit %3d r=%.2f  mean when <=2 decisions left %.2f, when >=6 left %.2f" % (k, c, near, far))
