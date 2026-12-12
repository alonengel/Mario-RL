import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/000/trace.npz"); z = np.load("work/feats_000.npz")
f = z["f"].reshape(-1, 64, 7, 7); valid = z["valid"]
x = t["x_before"].astype(float)
MC = 39.6; S = 256/84
bins = np.arange(-20, 44, 4)
for name, (a, b) in (("pit1", (1104, 1136)), ("pit2", (1376, 1424))):
    pl = MC + (a - x)/S
    print(name, "rel = pit_left_col - 8c (RF spans rel 0..35); bins", bins[:-1])
    for ch in (40, 43, 37, 4, 3, 6, 18):
        acc = np.zeros(len(bins)-1); cnt = np.zeros(len(bins)-1)
        for c in range(7):
            rel = pl - 8*c
            m = valid & (rel >= bins[0]) & (rel < bins[-1]) & (np.abs(x - a) < 400)
            k = np.digitize(rel[m], bins) - 1
            np.add.at(acc, k, f[m, ch, 6, c]); np.add.at(cnt, k, 1)
        print(f" ch{ch:2d}", acc/np.maximum(cnt,1))
    print("  cnt", cnt)
