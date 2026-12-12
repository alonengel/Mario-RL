"""Mario-centred conv3 features: which channels (at the grid cell on Mario, and its neighbours) tell
falling from rising?  python work/motion2.py CALL"""
import sys
import numpy as np
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
P = np.load(f"work/pos_{call}.npz")
S = np.load(f"work/state_{call}.npz")
feat = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
row, col = P["row"], P["col"]
# grid cell whose receptive-field centre (8k + 17.5) is nearest to Mario's centre
gr = np.clip(np.rint((row + 3 - 17.5) / 8), 0, 6).astype(int)
gc = np.clip(np.rint((col + 3 - 17.5) / 8), 0, 6).astype(int)
n = len(row)
idx = np.arange(n)
for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
    r = np.clip(gr + dr, 0, 6); c = np.clip(gc + dc, 0, 6)
    V = feat[idx, :, r, c]  # (n, 64)
    mf, mr, ma, mw = V[S["fall"]].mean(0), V[S["rise"]].mean(0), V[S["apex"]].mean(0), V[S["walk"]].mean(0)
    sd = V.std(0) + 1e-3
    print(f"cell offset (row {dr:+d}, col {dc:+d}):  channel: fall / rise / apex / walk   [frac>0.05 fall, rise]")
    sc = (mf - np.maximum(mr, ma)) / sd
    print("   FALL> : " + "  ".join(f"ch{ch}: {mf[ch]:.2f}/{mr[ch]:.2f}/{ma[ch]:.2f}/{mw[ch]:.2f} [{(V[S['fall']][:, ch] > 0.05).mean():.2f},{(V[S['rise']][:, ch] > 0.05).mean():.2f}]" for ch in np.argsort(-sc)[:5]))
    sc = (mr - np.maximum(mf, ma)) / sd
    print("   RISE> : " + "  ".join(f"ch{ch}: {mf[ch]:.2f}/{mr[ch]:.2f}/{ma[ch]:.2f}/{mw[ch]:.2f} [{(V[S['fall']][:, ch] > 0.05).mean():.2f},{(V[S['rise']][:, ch] > 0.05).mean():.2f}]" for ch in np.argsort(-sc)[:5]))
