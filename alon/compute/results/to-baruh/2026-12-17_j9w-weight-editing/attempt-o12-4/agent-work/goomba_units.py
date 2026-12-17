"""Units active just before successful goomba jumps (x 236..252, fresh R+A+B with high margin) vs
running decisions at x 1480..1515 (step-3 trace), and vs ordinary running."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("work/step3.npz"))
W9 = w["9.weight"]
Hs, xs, acts, qs, eps = [], [], [], [], []
for c in ["002", "003", "004"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    Hs.append(H); xs.append(t["x_before"]); acts.append(t["action"]); qs.append(H @ W9.T + w["9.bias"]); eps.append(t["episode"])
H, xb, act, q = np.concatenate(Hs), np.concatenate(xs), np.concatenate(acts), np.concatenate(qs)
jump = (xb >= 236) & (xb <= 252) & (q[:, 4] - q[:, 3] > 2)
late = (xb >= 1480) & (xb <= 1515)
run = (xb >= 900) & (xb <= 1050) & (q.max(1) > 60)
print("goomba-jump decisions %d, late approach %d, ordinary running %d" % (jump.sum(), late.sum(), run.sum()))
live = list(np.load("work/live_units.npy"))
rows = []
for k in live:
    rows.append((H[jump, k].mean() - H[run, k].mean(), k, H[jump, k].mean(), H[late, k].mean(), H[run, k].mean(), W9[4, k] - W9[3, k]))
rows.sort(reverse=True)
print("units most elevated at the first-goomba jump (vs ordinary running):")
for d, k, a, b, c, v in rows[:10]:
    print("  unit %3d jump %6.2f | late-approach %6.2f | running %6.2f | W9 RAB-RB %+.2f" % (k, a, b, c, v))
