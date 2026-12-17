"""Selectivity statistics of the 512 Linear-7 units for the pit-1 landing zone (understanding only; nothing is fitted).

Pre-activations of live units do not depend on the call's network (their 7.weight rows were never edited), so the
step-3 cache (cache3_CCC.npz) pools calls 0-4. Zones from zones.npz (p05_zones.py).
  TGT  = LAND (2) + HOP (3): ground level, x 944-999, after the pipe-4 landing, before the first take-off.
  PROT = RUN (4) + LJTO (5) + LJASC (6): the long-jump run-up from x 1000, its take-off and its ascent.
  OTHER = zone 0 (everything outside the pit-1 approach: start, G1, pipes 1-4, gaps, block group, pit 2, pairs ...).
For each unit: quantiles of TGT and HOP, max of PROT, max and q99.9 of OTHER, and the number of TGT/HOP rows above
max(PROT, OTHER) ("clean margin"). Units already used as copies (0,1,2,4,7,10) and dead units are skipped.
Usage: python p06_scan.py [TOP]  -> scan.txt
"""
import sys

import numpy as np

from p1lib import HERE, CALLS, cache

top = int(sys.argv[1]) if len(sys.argv) > 1 else 40
zz = np.load(HERE / "zones.npz")
P, Z, X = [], [], []
for call in CALLS:
    c = cache(call)
    zone = zz[f"zone_{call}"][c["rows"]]
    P.append(c["pre"])
    Z.append(zone)
P = np.concatenate(P)
Z = np.concatenate(Z)
tgt = np.isin(Z, [2, 3])
hop = Z == 3
prot = np.isin(Z, [4, 5, 6])
other = Z == 0
skip = {0, 1, 2, 4, 7, 10, 12, 13}
alive = (P > 0).any(0)
rows = []
for u in range(512):
    if u in skip or not alive[u]:
        continue
    p = P[:, u]
    mo, mp = p[other].max(), p[prot].max()
    thr = max(mo, mp)
    rows.append((u, np.median(p[tgt]), np.quantile(p[tgt], 0.25), p[hop].min(), np.median(p[hop]), mp, mo,
                 np.quantile(p[other], 0.999), int((p[tgt] > thr).sum()), int((p[hop] > thr).sum()),
                 int((p[tgt] > mp).sum()), int((p[hop] > mp).sum())))
rows.sort(key=lambda r: (-r[8], -r[9], -(r[1] - r[5])))
lines = [f"rows: TGT {tgt.sum()} (HOP {hop.sum()}), PROT {prot.sum()}, OTHER {other.sum()}",
         "unit  tgt_med tgt_q25 hop_min hop_med | prot_max other_max other_q999 | TGT>both HOP>both | TGT>prot HOP>prot"]
for r in rows[:top]:
    lines.append(f"{r[0]:4d} {r[1]:7.2f} {r[2]:7.2f} {r[3]:7.2f} {r[4]:7.2f} | {r[5]:8.2f} {r[6]:9.2f} {r[7]:10.2f} | "
                 f"{r[8]:8d} {r[9]:8d} | {r[10]:8d} {r[11]:8d}")
lines.append("\nranked by TGT above PROT only (ignoring the rest of the level):")
rows.sort(key=lambda r: (-r[10], -r[11]))
for r in rows[:top]:
    lines.append(f"{r[0]:4d} {r[1]:7.2f} {r[2]:7.2f} {r[3]:7.2f} {r[4]:7.2f} | {r[5]:8.2f} {r[6]:9.2f} {r[7]:10.2f} | "
                 f"{r[8]:8d} {r[9]:8d} | {r[10]:8d} {r[11]:8d}")
(HERE / "scan.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
