"""Which units mark the Left braking on/over pipe 4? (understanding only; a Left veto only acts where Left is greedy)

Step-3 greedy (cache3, non-random rows), calls 0-4 pooled; live-unit pre-activations are network independent.
  TARGET = step-3 greedy-Left rows with x in [898, 965], Mario above ground level (feet <= 66: on the pipe top or in
           the air), before the pipe-4 landing.
  EARLY  = step-3 greedy-Left rows with x < 736 (start, G1, pipes 1-2, pipe-2 apex brakes, gap 2-3): must stay.
  P3     = step-3 greedy-Left rows with x in [736, 898) (pipe 3 / gap 3-4 / pipe-4 base): reported separately.
  LATE   = step-3 greedy-Left rows with x > 965 (pit-1 run-up/apex, block group, pit 2, pair ...): reported.
For each unit: TARGET quantiles, EARLY max, and how many TARGET rows exceed the EARLY max; P3 / LATE rows above it.
Usage: python p16_leftscan.py [TOP] -> leftscan.txt
"""
import sys

import numpy as np

from p1lib import HERE, CALLS, cache, load, HOLDS_L

top = int(sys.argv[1]) if len(sys.argv) > 1 else 25
zz = np.load(HERE / "zones.npz")
P, X, RB, G, RND, Z = [], [], [], [], [], []
for call in CALLS:
    c = cache(call)
    res, tr, z = load(call)
    P.append(c["pre"])
    X.append(tr["x_before"][c["rows"]])
    RB.append(z["mario_row_bottom"][c["rows"]])
    G.append(c["q"].argmax(1))
    RND.append(tr["random"][c["rows"]].astype(bool))
    Z.append(zz[f"zone_{call}"][c["rows"]])
P, X, RB, G, RND, Z = (np.concatenate(a) for a in (P, X, RB, G, RND, Z))
left = HOLDS_L[G] & ~RND
# TARGET: x 898-965, above ground level, and not after the pipe-4 landing (zones 2-9 are after it, except DESC=1)
tgt = left & (X >= 898) & (X <= 965) & (RB >= 0) & (RB <= 66) & np.isin(Z, [0, 1])
early = left & (X < 736)
p3 = left & (X >= 736) & (X < 898)
late = left & (X > 965)
print(f"greedy-Left rows: TARGET {tgt.sum()}, EARLY {early.sum()}, P3 {p3.sum()}, LATE {late.sum()}")
res_ = []
for u in range(512):
    p = P[:, u]
    if not (p > 0).any():
        continue
    em = p[early].max()
    res_.append((u, np.quantile(p[tgt], 0.25), np.median(p[tgt]), em, int((p[tgt] > em).sum()),
                 int((p[p3] > em).sum()), int((p[late] > em).sum())))
res_.sort(key=lambda r: -r[4])
lines = ["unit  tgt_q25 tgt_med | early_max | TGT>early  P3>early  LATE>early"]
for r in res_[:top]:
    lines.append(f"{r[0]:4d} {r[1]:7.2f} {r[2]:7.2f} | {r[3]:9.2f} | {r[4]:9d} {r[5]:9d} {r[6]:11d}")
(HERE / "leftscan.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
