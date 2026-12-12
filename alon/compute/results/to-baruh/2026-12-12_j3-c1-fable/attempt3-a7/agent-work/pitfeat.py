import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32).reshape(-1, 64, 7, 7); valid = f["valid"]
pic = t["picture"]; xb = t["x_before"]
N = len(pic)
# pit detection: sky-valued run in ground rows 76..82
pl = np.full(N, -1); pr = np.full(N, -1)
for i in range(N):
    sky = (np.abs(pic[i, 76:83].astype(int) - 137) <= 2).all(0)
    cols = np.where(sky)[0]
    if len(cols) >= 4:
        # first run
        runs = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)
        run = max(runs, key=len)
        pl[i], pr[i] = run[0], run[-1]
np.savez(f"work/pit_{call:03d}.npz", pl=pl, pr=pr)
has = pl >= 0
print("frames with pit visible", has.sum(), "of", N)
# x ranges where pit visible
for lo, hi in ((900, 1200), (1200, 1500), (2200, 2600), (2600, 3200)):
    m = has & (xb >= lo) & (xb < hi)
    if m.any():
        print(f"x in [{lo},{hi}): {m.sum()} frames; (x - 3.048*pl) mean {np.mean(xb[m] - 3.048*pl[m]):.1f}; width mean {np.mean(pr[m]-pl[m]+1):.1f}")
nop = valid & ~has
base = X[nop].mean(0)   # (64,7,7)
# For each channel: mean activation at row 6 (and 5), for each col, binned by pit left edge
bins = [(c, c+6) for c in range(30, 84, 6)]
out = []
for ch in range(64):
    for rr in (5, 6):
        tab = np.zeros((len(bins), 7))
        for bi, (a, b) in enumerate(bins):
            m = valid & has & (pl >= a) & (pl < b) & (pr - pl >= 5)
            tab[bi] = X[m, ch, rr].mean(0) if m.any() else np.nan
        dev = tab - base[ch, rr][None]
        out.append((np.nanmax(np.abs(dev)), ch, rr, tab, base[ch, rr]))
out.sort(key=lambda r: -r[0])
for score, ch, rr, tab, b in out[:14]:
    print(f"== channel {ch} row {rr}: max deviation {score:.2f}; baseline (no pit) per col: {b}")
    for bi, (a, bb) in enumerate(bins):
        print(f"   pit left in [{a},{bb}): {tab[bi]}")
