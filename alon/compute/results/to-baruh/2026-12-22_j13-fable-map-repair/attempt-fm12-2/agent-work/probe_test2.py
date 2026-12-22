"""AND-unit test: 'Mario is at (r, c) now' AND 'he was one row higher/lower one decision ago'.
raw_p = match with the presence template (0 = no Mario there, 1 = Mario there)
raw_m = match with the movement template (0 = stayed, 1 = moved)
Looks at the distribution of both on real states, for the unit at Mario's own cell and for all other units."""
import sys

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
P = [5, 25, 50, 75, 95]

for d, name in ((+1, "DOWN (falling)"), (-1, "UP (rising)")):
    print("=====", name)
    rawm = np.full((len(phi), 13, 16), np.nan, np.float32)
    rawp = np.full((len(phi), 13, 16), np.nan, np.float32)
    rho = np.zeros((13, 16))
    for r in range(13):
        for c in range(3, 10):
            if not 0 <= r - d <= 12:
                continue
            T, fs, fm = move_template(w, r, c, d)
            Pt = 0.5 * (fs + fm) - empty
            rawm[:, r, c] = (phi - fs) @ (T / (T * T).sum())
            rawp[:, r, c] = (phi - empty) @ (Pt / (Pt * Pt).sum())
            rho[r, c] = (T @ Pt) / np.sqrt((T * T).sum() * (Pt * Pt).sum())
    print("cosine between movement and presence template, rows 1..10 x cols 5..8:\n", rho[1:11, 5:9])
    n = np.arange(len(phi))
    rr, cc = np.clip(row, 0, 12), np.clip(col, 3, 9)
    own_m, own_p = rawm[n, rr, cc], rawp[n, rr, cc]
    inrange = ok & (col >= 3) & (col <= 9) & ~np.isnan(own_m)
    moved = inrange & (np.sign(drow) == d)
    stay = inrange & (drow == 0)
    other = inrange & (np.sign(drow) == -d)
    for nm, m in (("moved", moved), ("stayed", stay), ("moved other way", other)):
        print(f"  own cell, {nm:16s} n={m.sum():5d} raw_m {np.percentile(own_m[m], P)}  raw_p {np.percentile(own_p[m], P)}")
    # all the units at cells where Mario is not
    mask = np.ones((len(phi), 13, 16), bool)
    mask[n, rr, cc] = False
    mask &= ~np.isnan(rawm)
    mask &= inrange[:, None, None]
    print(f"  other cells: raw_m {np.percentile(rawm[mask], [1, 5, 50, 95, 99, 99.9])} max {rawm[mask].max():.2f}   raw_p {np.percentile(rawp[mask], [1, 5, 50, 95, 99, 99.9])} max {rawp[mask].max():.2f}")
    # neighbours of Mario's cell (one row above / below)
    for dr in (-1, 1):
        r2 = rr + dr
        good = inrange & (r2 >= 0) & (r2 <= 12)
        v_m, v_p = rawm[n[good], r2[good], cc[good]], rawp[n[good], r2[good], cc[good]]
        keep = ~np.isnan(v_m)
        print(f"  unit one row {'above' if dr < 0 else 'below'} Mario: raw_m {np.percentile(v_m[keep], [5, 50, 95, 99])} raw_p {np.percentile(v_p[keep], [5, 50, 95, 99])}")
    for g in (1.0, 2.0, 3.0):
        for th in (0.3, 0.5):
            act = rawm + g * (rawp - 1.0) - th
            a_own = act[n, rr, cc]
            a_oth = np.where(mask, act, -9)
            tot = np.nansum(np.maximum(np.where(np.isnan(act), 0, act), 0), axis=(1, 2))
            print(f"  g={g} th={th}: detect moved {np.mean(a_own[moved] > 0):.3f} | false: stayed own {np.mean(a_own[stay] > 0):.4f} other-way own {np.mean(a_own[other] > 0):.4f}"
                  f" | any unit on: moved {np.mean(tot[moved] > 0):.3f} stayed {np.mean(tot[stay] > 0):.4f} other-way {np.mean(tot[other] > 0):.4f}")
