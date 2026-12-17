import numpy as np

Fs, xs, eps, cs = [], [], [], []
for c in ["000", "001", "002", "003", "004"]:
    F = np.load("work/feats_" + c + ".npy")[:, 2753]
    t = np.load("log/calls/" + c + "/trace.npz")
    Fs.append(F); xs.append(t["x_before"]); eps.append(t["episode"]); cs.append(np.full(len(F), int(c)))
f, xb, ep, cl = map(np.concatenate, (Fs, xs, eps, cs))
for T in [3.0, 3.5, 4.0, 4.5]:
    m = f > T
    h = np.histogram(xb[m], bins=[0, 200, 400, 600, 800, 1000, 1200, 1300, 1400, 1440, 1470, 1490, 1510, 1530, 1600, 2000])
    print("f2753 > %.1f: %d states: %s" % (T, m.sum(), " ".join("%d-%d:%d" % (h[1][i], h[1][i + 1], h[0][i]) for i in range(len(h[0])) if h[0][i])))
# time course in a few late approaches (call 004)
t = np.load("log/calls/004/trace.npz")
F4 = np.load("work/feats_004.npy")[:, 2753]
for e in [2, 9, 12]:
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= 1380))
    print("ep %d: " % e + " ".join("%d:%.1f" % (t["x_before"][i], F4[i]) for i in idx))
