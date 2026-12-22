"""Movement template made blind to 'Mario is simply here / not here':
T_perp = T - (T.P / P.P) P,  P = features('Mario stays at the cell') - features('no Mario').
unit(r, c) = relu((phi - phi_stay) . T_perp / (T_perp . T) - th).  Validation on the baseline trace."""
import numpy as np

from conv import conv_feats, trace_stacks
from feat import labels
from lib import load
from probe import feats, move_template, scene

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w = dict(np.load("base.npz"))
res, t = load(0)
st, valid = trace_stacks(t)
phi = conv_feats(w, st).reshape(len(st), -1)
L = labels(t)
ok = L["ok"] & valid
drow, row, col = L["drow"], L["row"], L["col"]
empty = feats(w, [scene([None] * 4, 0)])[0]
n = np.arange(len(phi))

for d, name in ((+1, "DOWN (falling)"), (-1, "UP (rising)")):
    print("=====", name)
    raw = np.full((len(phi), 13, 16), np.nan, np.float32)
    for r in range(13):
        for c in range(2, 11):
            if not 0 <= r - d <= 12:
                continue
            T, fs, fm = move_template(w, r, c, d)
            P = fs - empty
            Tp = T - (T @ P) / (P @ P) * P
            raw[:, r, c] = (phi - fs) @ (Tp / (Tp @ T))
    rr, cc = np.clip(row, 0, 12), np.clip(col, 2, 10)
    own = raw[n, rr, cc]
    inrange = ok & (col >= 2) & (col <= 10) & ~np.isnan(own)
    moved = inrange & (np.sign(drow) == d)
    stay_g = inrange & (drow == 0) & L["below"]
    stay_a = inrange & (drow == 0) & ~L["below"]
    other = inrange & (np.sign(drow) == -d)
    P5 = [1, 5, 25, 50, 75, 95, 99]
    for nm, m in (("moved", moved), ("stayed ground", stay_g), ("stayed air", stay_a), ("moved other way", other)):
        print(f"  own cell, {nm:16s} n={m.sum():5d} raw pct{P5} {np.percentile(own[m], P5)}")
    mask = np.ones((len(phi), 13, 16), bool)
    mask[n, rr, cc] = False
    mask &= ~np.isnan(raw)
    mask &= inrange[:, None, None]
    print(f"  other cells: raw pct [1,5,50,95,99,99.9] {np.percentile(raw[mask], [1, 5, 50, 95, 99, 99.9])} max {raw[mask].max():.2f}")
    rawz = np.where(np.isnan(raw), -9, raw)
    for th in (0.3, 0.4, 0.5):
        tot = np.maximum(rawz - th, 0).sum(axis=(1, 2))
        print(f"  th={th}: any unit on: moved {np.mean(tot[moved] > 0):.3f} | stayed ground {np.mean(tot[stay_g] > 0):.4f} stayed air {np.mean(tot[stay_a] > 0):.4f} other way {np.mean(tot[other] > 0):.4f}"
              f" | own unit on: moved {np.mean(own[moved] > th):.3f}")
