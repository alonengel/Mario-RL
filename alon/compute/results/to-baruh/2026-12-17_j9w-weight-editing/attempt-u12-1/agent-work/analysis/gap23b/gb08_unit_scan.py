"""Lever (b): is there a trained unit whose thresholded copy fires in the gap descent when Mario is high (feet <= 60)
but never where A must be held or pressed? Step-4 pre-activations (cache4) on the recorded observations of calls 0-5.

Targets  T_HI : GD rows (gb07) with feet 0..60 where step 4 holds A (the premature descent presses/holds).
         T_ALL: all GD rows where step 4 holds A (any height, incl. PRE).
Protected (A must stay; step-4 greedy holds A there):
  GA   gap-floor take-off ascents (pipe-3 run-up jumps, the C1 zone)
  TH   top-hop ascents from the pipe-2 top
  LJA  long-jump ascents (take-off x 480-590)
  RISE all rising airborne rows anywhere in the level where step 4 holds A
  TKO  take-off rows anywhere (can_jump and step 4 presses A)
  APX  pipe-2 apex rows (any action; a release push could replace a brake)
For every unit live in step 4 (max pre > 0 somewhere), prints the target quantiles, the protected maxima and the share
of targets above max(protected) - i.e. the best possible clean threshold. Sorted by T_HI coverage.
Writes out_gb08_unit_scan.txt.
Usage: python work/analysis/gap23b/gb08_unit_scan.py"""
import numpy as np
from gblib import load, HERE, CALLS, cache, HA

S = dict(np.load(HERE / "sets_gb.npz"))
P, TH_, TA_, PR = [], [], [], {k: [] for k in ("GA", "TH", "LJA", "RISE", "TKO", "APX")}
for call in CALLS:
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    pre = c["pre"]
    g4 = c["q"].argmax(1)
    holdA = HA[g4]
    ft = z["mario_row_bottom"][rows]
    gd = S[f"c{call}_GD"]
    asc = z["ascending"][rows].astype(bool)
    cj = z["can_jump"][rows].astype(bool)
    rnd = tr["random"][rows]
    P.append(pre)
    TH_.append(gd & (ft >= 0) & (ft <= 60) & holdA)
    TA_.append(gd & holdA)
    PR["GA"].append(S[f"c{call}_GA"] & holdA)
    PR["TH"].append(S[f"c{call}_TH"] & holdA)
    PR["LJA"].append(S[f"c{call}_LJA"] & holdA)
    PR["RISE"].append(asc & holdA)
    PR["TKO"].append(cj & holdA)
    PR["APX"].append(S[f"c{call}_APEX"])
P = np.concatenate(P)
T_HI = np.concatenate(TH_)
T_ALL = np.concatenate(TA_)
PR = {k: np.concatenate(v) for k, v in PR.items()}
union = np.zeros(len(P), bool)
for v in PR.values():
    union |= v
live = np.flatnonzero(P.max(0) > 0)
print(f"rows {len(P)}; targets T_HI {T_HI.sum()}, T_ALL {T_ALL.sum()}; protected: " +
      ", ".join(f"{k} {v.sum()}" for k, v in PR.items()) + f"; union {union.sum()}; live units {len(live)}")
res = []
for u in live:
    p = P[:, u]
    t = p[T_HI]
    pm = {k: p[v].max() for k, v in PR.items()}
    m = p[union].max()
    m999 = np.quantile(p[union], 0.999)
    res.append((u, np.quantile(t, 0.1), np.median(t), t.max(), pm, m, m999, (t > m).mean(), (p[T_ALL] > m).mean(),
                (t > m999).mean()))
res.sort(key=lambda r: -r[7] - 0.01 * r[9])
lines = ["unit | T_HI q10 med max | protected max: GA TH LJA RISE TKO APX | union max, q99.9 | share T_HI > max, T_ALL > max, T_HI > q99.9"]
for r in res[:40]:
    pm = r[4]
    lines.append(f"{r[0]:4d} | {r[1]:7.2f} {r[2]:7.2f} {r[3]:7.2f} | {pm['GA']:7.2f} {pm['TH']:7.2f} {pm['LJA']:7.2f} {pm['RISE']:7.2f} "
                 f"{pm['TKO']:7.2f} {pm['APX']:7.2f} | {r[5]:7.2f} {r[6]:7.2f} | {r[7]:.3f} {r[8]:.3f} {r[9]:.3f}")
# scene-restricted variant: protected rows only in x 560-760 (a gate that is silent elsewhere is checked later)
lines.append("")
lines.append("scene-only protection (protected rows restricted to x 560-760):")
xs = np.concatenate([load(c)[1]["x_before"][cache(c)["rows"]] for c in CALLS])
scene = (xs >= 560) & (xs <= 760)
res2 = []
for u in live:
    p = P[:, u]
    t = p[T_HI]
    m = p[union & scene].max()
    res2.append((u, np.median(t), m, (t > m).mean(), (p[T_ALL] > m).mean(), p[~scene].max()))
res2.sort(key=lambda r: -r[3])
lines.append("unit | T_HI med | scene-protected max | share T_HI > max | share T_ALL > max | max outside x 560-760")
for r in res2[:25]:
    lines.append(f"{r[0]:4d} | {r[1]:7.2f} | {r[2]:7.2f} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:7.2f}")
txt = "\n".join(lines)
print(txt)
(HERE / "out_gb08_unit_scan.txt").write_text(txt + "\n", encoding="utf-8")
