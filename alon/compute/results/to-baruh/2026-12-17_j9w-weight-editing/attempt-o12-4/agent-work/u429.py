"""Where is the pre-activation of unit 429 (and 429+339) high? All traces, step-3 weights."""
import numpy as np

w = dict(np.load("work/step3.npz"))
for combo in [(429,), (429, 339)]:
    print("=== combo", combo)
    pres, xs, qs = [], [], []
    for c in ["000", "001", "002", "003", "004"]:
        Fe = np.load("work/feats_" + c + ".npy")
        t = np.load("log/calls/" + c + "/trace.npz")
        pre = sum(Fe @ w["7.weight"][k] + w["7.bias"][k] for k in combo)
        pres.append(pre); xs.append(t["x_before"]); qs.append(t["q"].max(1))
    pre, xb, mq = np.concatenate(pres), np.concatenate(xs), np.concatenate(qs)
    for T in [25, 30, 35, 40]:
        m = pre > T
        hist = np.histogram(xb[m], bins=[0, 200, 240, 260, 330, 500, 650, 760, 900, 1100, 1300, 1450, 1490, 1530, 2000, 3200])
        print("  T=%d: %d states; x-hist: %s" % (T, m.sum(), " ".join("%d-%d:%d" % (hist[1][i], hist[1][i + 1], hist[0][i]) for i in range(len(hist[0])) if hist[0][i])))
