"""Which live units are specific to the approach of the first pit (x ~1000..1110)?"""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("base.npz"))
W9 = w["9.weight"]
Hs, xs, qs, eps, sts, acts, calls = [], [], [], [], [], [], []
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Hs.append(t["hidden"].astype(np.float32)); xs.append(t["x_before"]); qs.append(t["q"])
    eps.append(t["episode"]); sts.append(t["step"]); acts.append(t["action"]); calls += [c] * len(t["step"])
H, xb, q, ep, st, act = map(np.concatenate, (Hs, xs, qs, eps, sts, acts))
calls = np.array(calls)
maxq = q.max(1)
live = np.load("work/live_units.npy")
pit = (xb >= 1040) & (xb <= 1110) & (maxq > 20)
other = ((xb < 1000) | (xb > 1150)) & (maxq > 50)
print("pit-approach decisions:", pit.sum(), " other normal decisions:", other.sum())
print("greedy actions in pit approach:", {names[a]: int(c) for a, c in zip(*np.unique(act[pit], return_counts=True))})
sel = []
for k in live:
    a, b = H[pit, k].mean(), H[other, k].mean()
    sel.append((a - b, k, a, b))
sel.sort(reverse=True)
print("units more active at the pit approach than in other normal play:")
for d, k, a, b in sel[:10]:
    adv = W9[:, k] - W9[:, k].mean()
    best = np.argsort(-adv)[:3]
    worst = np.argsort(adv)[:3]
    print("  unit %3d pit %6.2f other %6.2f | favors %s | disfavors %s" % (
        k, a, b, ", ".join("%s %+.2f" % (names[j], adv[j]) for j in best), ", ".join("%s %+.2f" % (names[j], adv[j]) for j in worst)))
