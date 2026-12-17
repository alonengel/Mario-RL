"""Mean per-unit contribution to Q[RAB]-Q[RB] at first-goomba jump presses vs the late approach (step-3 net)."""
import numpy as np

w = dict(np.load("work/step3.npz"))
d = w["9.weight"][4] - w["9.weight"][3]
Hs, xs, acts, qs, rs, eps = [], [], [], [], [], []
for c in ["002", "003", "004"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    Hs.append(H); xs.append(t["x_before"]); acts.append(t["action"]); qs.append(H @ w["9.weight"].T + w["9.bias"])
H, xb, act, q = map(np.concatenate, (Hs, xs, acts, qs))
jump = (xb >= 240) & (xb <= 252) & (q[:, 4] - q[:, 3] > 1)
late = (xb >= 1486) & (xb <= 1512)
run = (xb >= 160) & (xb <= 230) & (q[:, 4] - q[:, 3] < 0)
cj, cl, cr = (H[jump] * d).mean(0), (H[late] * d).mean(0), (H[run] * d).mean(0)
print("n jump %d late %d run %d | mean RAB-RB: jump %.2f late %.2f run %.2f" % (
    jump.sum(), late.sum(), run.sum(), (q[jump, 4] - q[jump, 3]).mean(), (q[late, 4] - q[late, 3]).mean(), (q[run, 4] - q[run, 3]).mean()))
order = np.argsort(-(cj - cr))[:10]
print("units pushing the first-goomba jump (contribution jump vs pre-jump running), and their late-approach contribution:")
for k in order:
    print("  unit %3d: jump %+6.2f (h %.1f) | pre-jump run %+6.2f (h %.1f) | late %+6.2f (h %.1f)" % (
        k, cj[k], H[jump, k].mean(), cr[k], H[run, k].mean(), cl[k], H[late, k].mean()))
