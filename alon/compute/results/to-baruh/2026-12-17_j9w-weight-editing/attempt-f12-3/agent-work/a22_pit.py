"""Pits in the picture: where are they, and which conv features (bottom row of the 7x7 map) see them?
A column is 'pit' when rows 75..82 are all sky-coloured (135..139). Statistics only.  a22 CALL [CALL ...]"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=250)
w = load_w()
Fs, Ps, Xs, Es = [], [], [], []
for call in [int(v) for v in sys.argv[1:]]:
    tr, res = load_call(call)
    idx, st = stacks(tr)
    newest = st[:, 3].astype(int)
    pit = ((newest[:, 75:83, :] >= 135) & (newest[:, 75:83, :] <= 139)).all(1)  # (N, 84) bool per column
    sel = np.flatnonzero(pit.any(1) | (np.arange(len(idx)) % 4 == 0))  # all pit frames + a quarter of the rest
    F = feats(w, st[sel]).reshape(-1, 64, 7, 7)
    Fs.append(F[:, :, 6, :]); Ps.append(pit[sel]); Xs.append(tr["x_before"][idx][sel]); Es.append(tr["episode"][idx][sel] + 100 * call)
F, pit, x, ep = np.concatenate(Fs), np.concatenate(Ps), np.concatenate(Xs), np.concatenate(Es)
print("frames used:", len(F), " with a pit somewhere:", int(pit.any(1).sum()))
haspit = pit.any(1)
left = np.where(haspit, pit.argmax(1), -1)  # first pit column
width = pit.sum(1)
print("pit frames by x of Mario (hundreds):", np.unique(x[haspit] // 100 * 100, return_counts=True))
print("pit widths (columns):", np.unique(width[haspit], return_counts=True))
# for each cell of the bottom row: frames where the pit covers the centre 8 columns of the cell's field vs frames without any pit
for c in range(2, 7):
    centre = slice(8 * c + 14, 8 * c + 22)
    A = pit[:, centre].all(1)
    B = ~haspit
    if A.sum() < 5:
        print(f"cell (6,{c}): only {A.sum()} frames with a pit at its centre"); continue
    fa, fb = F[A][:, :, c], F[B][:, :, c]
    gap_hi = fa.min(0) - np.quantile(fb, 0.995, axis=0)   # feature larger over a pit
    gap_lo = np.quantile(fb, 0.005, axis=0) - fa.max(0)   # feature smaller over a pit
    print(f"\ncell (6,{c}) centre columns {centre.start}-{centre.stop - 1}: {A.sum()} pit frames, {B.sum()} no-pit frames")
    for name, gap in (("larger over pit", gap_hi), ("smaller over pit", gap_lo)):
        o = np.argsort(-gap)[:5]
        print(f"  {name}: " + "; ".join(f"ch {ch}: pit [{fa[:, ch].min():.2f},{fa[:, ch].max():.2f}] no-pit q0.5%..q99.5% [{np.quantile(fb[:, ch], .005):.2f},{np.quantile(fb[:, ch], .995):.2f}] gap {gap[ch]:.2f}" for ch in o))
np.savez("work/pit_data.npz", F=F.astype(np.float32), pit=pit, x=x, ep=ep)
