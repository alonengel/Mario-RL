"""Do the conv features (input of Linear 7) encode Mario's vertical motion? Statistics only.
For each of the 64 channels: the feature at the 7x7 cell nearest Mario (cell (i,j) sees picture rows/cols 8i..8i+35),
and the channel's sum over all 49 cells. d' for descending vs ascending and vs on-ground (non-stuck, reliable rows).
Usage: python work/analysis/enemies/conv_motion.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, valid_rows, obs_for, features  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
w = base()
vr = valid_rows(tr)
ok = z["mario_reliable"][vr] & (tr["q"][vr].max(1) > 20)
rows = vr[ok]
F = features(w, obs_for(tr, rows)).reshape(len(rows), 64, 7, 7)
np.save(HERE / "feat_nonstuck.npy", F.astype(np.float16))
np.save(HERE / "feat_nonstuck_rows.npy", rows)
mr = (z["mario_row_top"][rows] + z["mario_row_bottom"][rows]) / 2
mc = z["mario_col"][rows]
ci = np.clip(np.round((mr - 17.5) / 8).astype(int), 0, 6)
cj = np.clip(np.round((mc - 17.5) / 8).astype(int), 0, 6)
at = F[np.arange(len(rows)), :, ci, cj]          # (n, 64)
tot = F.sum((2, 3))
desc = z["descending"][rows]
asc = z["ascending"][rows]
gnd = z["on_ground"][rows]
print("rows", len(rows), "desc", desc.sum(), "asc", asc.sum(), "gnd", gnd.sum())


def dp(X, a, b):
    return (X[a].mean(0) - X[b].mean(0)) / np.sqrt(0.5 * (X[a].var(0) + X[b].var(0)) + 1e-6)


for name, X in (("at Mario's cell", at), ("channel sum", tot)):
    da, dg = dp(X, desc, asc), dp(X, desc, gnd)
    s = np.minimum(da, dg)
    print(f"\n{name}: channels most selective for descending (min d'):")
    for c in np.argsort(-s)[:8]:
        print(f"  ch {c:2d} d'(desc-asc) {da[c]:+.2f} d'(desc-gnd) {dg[c]:+.2f} means desc {X[desc,c].mean():.2f} asc {X[asc,c].mean():.2f} gnd {X[gnd,c].mean():.2f}")
    da2, dg2 = dp(X, asc, desc), dp(X, asc, gnd)
    s2 = np.minimum(da2, dg2)
    print(f" {name}: channels most selective for ascending:")
    for c in np.argsort(-s2)[:5]:
        print(f"  ch {c:2d} d'(asc-desc) {da2[c]:+.2f} d'(asc-gnd) {dg2[c]:+.2f}")
