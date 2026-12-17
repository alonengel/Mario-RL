"""Hand-restricted copies of trained Linear-7 rows: separation on ALL recorded states of calls 0-4.

A restricted copy of unit u to a block of grid cells keeps 7.weight[u, ch*49 + r*7 + c] for (r, c) in the block (all 64
channels) and zeros the other cells; the bias is 7.bias[u]. Its pre-activation on every valid row of calls 0-4 is
feat @ row + bias (exact float32 features).
Reports, per copy:
  quantiles per situation set (ground-level LAND_AH, LAND_AR, PRE, POST1, POST2, K1, K2, K3, RUN; FALL, APEXR all heights;
  STUCK), and the share of LAND rows (ground level) above the max / q99.9 / q99 of the 'forbidden' rows (K1, K2, K3,
  RUN, POST1, POST2, APEXR, STUCK; all heights)
  per-zone medians (LAND | POST1 | K1 | RUN)
Usage: python work/analysis/landing/la11_restricted.py U:R0-R1:C0-C1 [U:R0-R1:C0-C1 ...]   e.g. 139:5-6:1-4
       (U alone = the full unit)"""
import sys

import numpy as np

from lalib import HERE, CALLS, feats, load_weights, NETS, ZNAMES

S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
w = load_weights(NETS["try3"])
specs = sys.argv[1:] or ["139:5-6:1-4"]


def parse(spec):
    p = spec.split(":")
    u = int(p[0])
    mask = np.zeros((7, 7), bool)
    if len(p) == 1:
        mask[:] = True
    else:
        r0, r1 = (int(v) for v in p[1].split("-"))
        c0, c1 = (int(v) for v in p[2].split("-"))
        mask[r0:r1 + 1, c0:c1 + 1] = True
    row = w["7.weight"][u].astype(np.float64).reshape(64, 7, 7) * mask[None]
    return u, mask, row.reshape(-1), float(w["7.bias"][u])


rows_sp = [parse(s) for s in specs]
vals = {s: [] for s in specs}
for c in CALLS:
    fc = np.asarray(feats(c), dtype=np.float64)
    for s, (u, mask, row, b) in zip(specs, rows_sp):
        vals[s].append(fc @ row + b)
st = S["set"]
gl = S["level"] == 0
nonstuck = ~S["stuck"].astype(bool)
G = {"LAND_AH": (st == sid["LAND"]) & gl & (S["ahp"] == 1) & nonstuck,
     "LAND_AR": (st == sid["LAND"]) & gl & (S["ahp"] == 0) & nonstuck}
for k in ("PRE", "POST1", "POST2", "K1", "K2", "K3", "RUN"):
    G[k] = (st == sid[k]) & gl & nonstuck
G["FALL"] = st == sid["FALL"]
G["APEXR"] = st == sid["APEXR"]
G["STUCK"] = st == sid["STUCK"]
FORB = np.isin(st, [sid[k] for k in ("K1", "K2", "K3", "RUN", "POST1", "POST2", "APEXR", "STUCK")])
LAND = G["LAND_AH"] | G["LAND_AR"]
out = []
for s in specs:
    v = np.concatenate(vals[s])
    out.append(f"\n===== restricted copy {s} =====")
    for k, m in G.items():
        x = v[m]
        out.append(f"  {k:8s} n {m.sum():6d}  q10 {np.quantile(x, .1):7.2f} median {np.median(x):7.2f} q90 {np.quantile(x, .9):7.2f} "
                   f"q99 {np.quantile(x, .99):7.2f} max {x.max():7.2f}")
    f = v[FORB]
    for qn, thr in (("max", f.max()), ("q99.9", np.quantile(f, .999)), ("q99", np.quantile(f, .99)), ("q95", np.quantile(f, .95))):
        out.append(f"  forbidden {qn} = {thr:7.2f}: LAND above {(v[LAND] > thr).mean():.3f} (AH {(v[G['LAND_AH']] > thr).mean():.3f}, "
                   f"AR {(v[G['LAND_AR']] > thr).mean():.3f}), PRE above {(v[G['PRE']] > thr).mean():.3f}")
    out.append("  per-zone medians: LAND | POST1 | K1 | RUN")
    for zi, zn in enumerate(ZNAMES):
        zm = S["zone"] == zi
        if not (LAND & zm).any():
            continue
        parts = []
        for m in (LAND, G["POST1"], G["K1"], G["RUN"]):
            mm = m & zm
            parts.append(f"{np.median(v[mm]):7.2f}" if mm.any() else "    -  ")
        out.append(f"    {zn:8s} " + " | ".join(parts))
txt = "\n".join(out)
print(txt)
(HERE / f"out_la11_{'_'.join(s.replace(':', '-') for s in specs)}.txt").write_text(txt, encoding="utf-8")
