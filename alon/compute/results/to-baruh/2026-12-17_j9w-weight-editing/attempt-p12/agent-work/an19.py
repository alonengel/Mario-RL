import numpy as np, sys
t = np.load("log/calls/000/trace.npz")
X = np.load("work/X_000.npy"); valid = np.load("work/valid_000.npy"); pos = np.load("work/pos_000.npy")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; pic = t["picture"]
c = pic[:, 9, 29].astype(int)
dx3 = np.zeros(len(x)); maxx = np.zeros(len(x))
for e in np.unique(ep):
    m = np.flatnonzero(ep == e); dx3[m[3:]] = x[m[3:]] - x[m[:-3]]; maxx[m] = np.maximum.accumulate(x[m])
still = valid & (np.abs(dx3) <= 2)
# phase of each of the 4 stacked frames from the coin pixel itself (robust, no cycle model)
ph = np.where(c > 150, 0, np.where(c > 100, 1, 2))
phs = np.stack([np.roll(ph, k) for k in (3, 2, 1, 0)], 1)     # oldest..newest (valid rows only)
key = phs[:, 0] * 27 + phs[:, 1] * 9 + phs[:, 2] * 3 + phs[:, 3]
names = {0: "BBBB", 1: "BBBM", 4: "BBMM", 14: "BMMD", 41: "MMDD", 43: "MDDM", 76: "DDMM", 66: "DMMB", 36: "MMBB", 27: "MBBB"}
cats = {"wall594": still & (np.abs(x - 594) <= 1), "wall722": still & (np.abs(x - 722) <= 1), "wall898": still & (np.abs(x - 897) <= 2),
        "edge611": still & (np.abs(x - 611) <= 1) & (maxx > 700), "edge812": still & (np.abs(x - 812) <= 1), "edge483": still & (np.abs(x - 483) <= 1)}
feats = [197, 2597, 1178, 1863, 1177, 196]
for f in feats:
    print(f"feature f{f}: mean (sd) by stack phase pattern")
    print("            " + " ".join(f"{names[k]:>11s}" for k in names))
    for cn, m in cats.items():
        row = []
        for k in names:
            mm = m & (key == k)
            row.append(f"{X[mm, f].mean():5.2f}({X[mm, f].std():4.2f})" if mm.sum() > 2 else "     -     ")
        print(f"  {cn:8s} n={m.sum():5d} " + " ".join(row))
