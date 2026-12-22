"""Does a unit wired to the 'moved down' / 'moved up' template separate real states? (validation on the
baseline trace; nothing is fitted to the trace)"""
import numpy as np

from conv import conv_feats, trace_stacks
from feat import labels
from lib import load
from probe import move_template

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w = dict(np.load("base.npz"))
res, t = load(0)
st, valid = trace_stacks(t)
phi = conv_feats(w, st).reshape(len(st), -1)
L = labels(t)
ok = L["ok"] & valid
drow, row, col = L["drow"], L["row"], L["col"]

for d, name in ((+1, "DOWN (falling)"), (-1, "UP (rising)")):
    print("=====", name)
    target = ok & (drow == d) if d > 0 else ok & (drow == d)
    anyd = ok & (np.sign(drow) == d)
    print("real states that moved exactly one row:", target.sum(), " moved 2+ rows:", (anyd & ~target).sum())
    # per (row, col) unit: w = T / |T|^2, bias so that 'stayed' -> -0.5 and 'moved' -> +0.5
    acts = np.zeros((len(phi), 13, 16), np.float32)
    for r in range(13):
        for c in range(3, 10):
            if not 0 <= r - d <= 12:
                continue
            T, fs, fm = move_template(w, r, c, d)
            n2 = (T * T).sum()
            if n2 < 1e-6:
                continue
            wv = T / n2
            b = -(wv @ fs) - 0.5
            acts[:, r, c] = np.maximum(phi @ wv + b, 0)
    tot = acts.sum(axis=(1, 2))
    # the unit that matches Mario's real position
    own = acts[np.arange(len(phi)), np.clip(row, 0, 12), np.clip(col, 0, 15)]
    for nm, m in (("moved (target)", anyd), ("same row, on ground", ok & (drow == 0) & L["below"]),
                  ("same row, in air", ok & (drow == 0) & ~L["below"]), ("moved the other way", ok & (np.sign(drow) == -d))):
        print(f"  {nm:22s} n={m.sum():5d}  sum of all units: pct [5,25,50,75,95] {np.percentile(tot[m], [5, 25, 50, 75, 95])}  frac>0.25: {np.mean(tot[m] > 0.25):.3f}"
              f"   own-position unit: median {np.median(own[m]):.2f} frac>0.25 {np.mean(own[m] > 0.25):.3f}")
    # where do the target misses come from?
    miss = anyd & (tot <= 0.25)
    print("  misses by Mario col:", np.bincount(col[miss], minlength=16), " of ", np.bincount(col[anyd], minlength=16))
    print("  misses by Mario row:", np.bincount(row[miss], minlength=13), " of ", np.bincount(row[anyd], minlength=13))
