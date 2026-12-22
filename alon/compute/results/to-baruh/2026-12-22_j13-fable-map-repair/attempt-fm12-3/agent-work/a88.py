"""Would a stronger 'high' release unit (weight -2 -> -4) change much?  Offline on the step-7 trace (call 10), by situation and column."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
s7 = dict(np.load("log/steps/07/network.npz"))
w = {k: v.copy() for k, v in s7.items()}
U_HIGH = 1
J = [2, 4, 5, 7, 9]
w["8.weight"][J, U_HIGH] = np.float32(-4.0)
t, r = load_trace(10)
s, valid = stacks(t)
k = np.flatnonzero(valid & (t["step"] < 450))
S = s[k]; X = t["x_before"][k]
ok = np.array([all((S[i, f] == 3).sum() == 1 for f in range(4)) for i in range(len(S))])
S, X = S[ok], X[ok]
pos = np.array([[np.argwhere(S[i, f] == 3)[0] for f in range(4)] for i in range(len(S))])
r0, r1, r2, r3 = pos[:, :, 0].T; mc = pos[:, 3, 1]
P = S[:, 3]
gr = np.array([(r3[i] + 1 <= 12 and P[i][r3[i] + 1, mc[i]] == 1) for i in range(len(S))])
wall = np.array([(mc[i] + 1 <= 15 and P[i][r3[i], mc[i] + 1] == 1) for i in range(len(S))])
static = (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
q7, h7 = run(s7, S); q, h = run(w, S)
g7 = q7.argmax(1); g = q.argmax(1)
print("high unit active in", np.mean(h7[:, U_HIGH] > 0), "| greedy changed in", np.mean(g != g7))
cls = [("falling rows 5-7", ~gr & (r2 < r3) & (r3 >= 5) & (r3 <= 7)), ("falling row 8", ~gr & (r2 < r3) & (r3 == 8)), ("landing elevated (touch-down)", gr & (r2 < r3) & (r3 < 10)),
       ("landed elevated 1 ago", gr & (r3 < 10) & (r2 == r3) & (r1 < r3)), ("standing elevated, wall ahead, static", gr & (r3 < 10) & wall & static), ("standing elevated, wall ahead, moving", gr & (r3 < 10) & wall & ~static),
       ("standing elevated, no wall", gr & (r3 < 10) & ~wall & (r2 == r3) & (r1 == r3)), ("rising rows 5-7", ~gr & (r2 > r3) & (r3 >= 5) & (r3 <= 7)), ("rising rows <=4", ~gr & (r2 > r3) & (r3 <= 4)),
       ("apex rows <=7", ~gr & (r2 == r3) & (r3 <= 7)), ("ground row 10", gr & (r3 == 10))]
print(f"{'class':40s} {'n':>5s} | unit active / mean | P(A) step7 -> gain 4")
for cn, m in cls:
    if m.sum() < 5: continue
    print(f"{cn:40s} {int(m.sum()):5d} | {np.mean(h7[m, U_HIGH] > 0):.2f} / {h7[m, U_HIGH].mean():.2f} | {np.isin(g7[m], J).mean():.2f} -> {np.isin(g[m], J).mean():.2f}")
m = gr & (r3 < 10) & wall & static & (h7[:, U_HIGH] > 0)
print("static, standing elevated with wall ahead and unit active:", int(m.sum()), "states; x values:", sorted(set(X[m]))[:20])
