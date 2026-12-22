"""Step 6 = step 5 + the two 'pit directly ahead' units (462, 263) vote for R+A and R+A+B."""
import numpy as np
from common import *
from edits import *
w = {k: v.copy() for k, v in np.load("log/steps/05/network.npz").items()}
for u in (462, 263):
    w["8.weight"][2, u] += np.float32(0.3)
    w["8.weight"][4, u] += np.float32(0.3)
save(w, "work/step6.npz")
s5 = dict(np.load("log/steps/05/network.npz"))
for k in w:
    n = int((w[k] != s5[k]).sum())
    if n: print("differs from step 5:", k, n)
from desc import describe_all
J = [2, 4, 5, 7, 9]
for call in (7,):
    t, r = load_trace(call); d = describe_all(t)
    s, valid = stacks(t)
    keep = valid & (t["step"] < 450) & (d["mr"] >= 0)
    q5, _ = run(s5, s[keep]); q, _ = run(w, s[keep])
    dk = {k: v[keep] for k, v in d.items()}
    g5 = q5.argmax(1); g = q.argmax(1)
    gr = dk["ground"]
    print("greedy action changed in", np.mean(g != g5))
    for dx in (1, 2, 3, 4):
        m = gr & (dk["mr"] == 10) & (dk["pit_dx"] == dx)
        print(f"  ground, pit {dx} ahead: n={int(m.sum())} P(A) {np.isin(g5[m], J).mean():.2f} -> {np.isin(g[m], J).mean():.2f} ; P(R+A or R+A+B) {np.isin(g5[m], [2, 4]).mean():.2f} -> {np.isin(g[m], [2, 4]).mean():.2f}")
    m = gr & (dk["pit_dx"] > 6)
    print(f"  ground, no pit: P(A) {np.isin(g5[m], J).mean():.3f} -> {np.isin(g[m], J).mean():.3f}")
    m = ~gr & (dk["dr"] > 0)
    print(f"  falling: P(A) {np.isin(g5[m], J).mean():.3f} -> {np.isin(g[m], J).mean():.3f}")
    m = ~gr & (dk["dr"] > 0) & (dk["mr"] >= 8)
    print(f"  falling in rows 8-10: P(A) {np.isin(g5[m], J).mean():.3f} -> {np.isin(g[m], J).mean():.3f}")
