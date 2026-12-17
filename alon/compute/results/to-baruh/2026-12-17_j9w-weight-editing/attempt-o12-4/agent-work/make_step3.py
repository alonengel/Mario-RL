"""Step 3 candidate: step 2 + (-3) on L, L+A, L+B, L+A+B, Down, Up."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("work/step2.npz"))
w["9.bias"][[6, 7, 8, 9, 10, 11]] -= np.float32(3.0)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/step3.npz", **w)
print("9.bias:", np.round(w["9.bias"], 4))
w2 = dict(np.load("work/step2.npz"))
for c in ["000", "001", "002", "003"]:
    Fe = np.load("work/feats_" + c + ".npy")
    t = np.load("log/calls/" + c + "/trace.npz")
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    q2 = H @ w2["9.weight"].T + w2["9.bias"]
    g, g2 = q.argmax(1), q2.argmax(1)
    m = q2.max(1) >= 20
    stuck = H[:, 177] > 2
    hist = np.bincount(g[m], minlength=12)
    print("call %s: vs step2 changed %.1f%% (maxQ>=20); stuck->R+A+B %.1f%%; greedy mix: %s" % (
        c, np.mean(g[m] != g2[m]) * 100, np.mean(g[stuck] == 4) * 100,
        ", ".join("%s %.0f%%" % (names[a], hist[a] / m.sum() * 100) for a in np.argsort(-hist)[:6])))
