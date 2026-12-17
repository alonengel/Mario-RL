"""Step 1: repurpose a dead hidden unit as a thresholded 'stuck' detector that votes for right+A+B."""
import numpy as np

w = dict(np.load("base.npz"))
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
Fe = np.load("work/feats_000.npy")
pre_all = Fe @ W7.T + b7
dead = np.flatnonzero((pre_all <= 0).all(0))
k = int(dead[np.argmin(pre_all[:, dead].max(0))])      # the unit that is the most robustly dead
print("dead units:", len(dead), " chosen unit", k, " its max pre-activation on the baseline states: %.2f" % pre_all[:, k].max())

T, ALPHA = 10.0, 0.6
w["7.weight"][k, :] = W7[349, :] + W7[367, :]
w["7.bias"][k] = np.float32(b7[349] + b7[367] - T)
w["9.weight"][:, k] = 0.0
w["9.weight"][4, k] = np.float32(ALPHA)                  # action 4 = right + A + B
for key in w:
    assert w[key].dtype == np.float32
np.savez("work/step1.npz", **w)

# check on the recorded baseline states (decisions only, not new games)
t = np.load("log/calls/000/trace.npz")
q = t["q"]
h_new = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q_new = h_new @ w["9.weight"].T + w["9.bias"]
g0, g1 = q.argmax(1), q_new.argmax(1)
maxq = q.max(1)
for name, m in [("stuck (maxQ<5)", maxq < 5), ("mid (5..50)", (maxq >= 5) & (maxq < 50)), ("normal (>=50)", maxq >= 50)]:
    print("%-15s changed %.1f%%  now R+A+B %.1f%%" % (name, np.mean(g0[m] != g1[m]) * 100, np.mean(g1[m] == 4) * 100))
print("new unit activation: stuck median %.1f, normal max %.2f" % (np.median(h_new[maxq < 5, k]), h_new[maxq >= 50, k].max()))
