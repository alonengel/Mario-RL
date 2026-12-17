"""Conv features vs the pit-1 landing zone (understanding only).

TGT = zones LAND + HOP (ground, x 944-999 after the pipe-4 landing), PROT = RUN + LJTO + LJASC, OTHER = zone 0.
For each of the 3136 features (channel ch, grid row r, col c): TGT median / q25, PROT max, OTHER max and q99.9, and the
number of TGT rows above max(PROT, OTHER). Prints the 40 best by that count, then by TGT q25 - OTHER q99.9.
Usage: python p11_convscan.py -> convscan.txt
"""
import numpy as np

from p1lib import HERE, CALLS

zz = np.load(HERE / "zones.npz")
F, Z = [], []
for call in CALLS:
    c = np.load(HERE / f"cache3_{call:03d}.npz")
    F.append(np.load(HERE / f"feat_{call:03d}.npy"))
    Z.append(zz[f"zone_{call}"][c["rows"]])
F = np.concatenate(F).astype(np.float32)
Z = np.concatenate(Z)
tgt, prot, other = np.isin(Z, [2, 3]), np.isin(Z, [4, 5, 6]), Z == 0
ft, fp, fo = F[tgt], F[prot], F[other]
tmed, tq25 = np.median(ft, 0), np.quantile(ft, 0.25, axis=0)
pmax, omax, oq = fp.max(0), fo.max(0), np.quantile(fo, 0.999, axis=0)
cnt = (ft > np.maximum(pmax, omax)).sum(0)
cntp = (ft > pmax).sum(0)
lines = [f"TGT {tgt.sum()} PROT {prot.sum()} OTHER {other.sum()}",
         "feat   ch r c | tgt_med tgt_q25 | prot_max other_max other_q999 | TGT>both TGT>prot"]
for j in np.argsort(-cnt * 1000 - cntp)[:40]:
    ch, r, cc = j // 49, (j % 49) // 7, j % 7
    lines.append(f"{j:5d} {ch:3d} {r} {cc} | {tmed[j]:7.2f} {tq25[j]:7.2f} | {pmax[j]:8.2f} {omax[j]:9.2f} {oq[j]:10.2f} | "
                 f"{cnt[j]:8d} {cntp[j]:9d}")
lines.append("\nby TGT q25 - OTHER q99.9:")
for j in np.argsort(-(tq25 - oq))[:25]:
    ch, r, cc = j // 49, (j % 49) // 7, j % 7
    lines.append(f"{j:5d} {ch:3d} {r} {cc} | {tmed[j]:7.2f} {tq25[j]:7.2f} | {pmax[j]:8.2f} {omax[j]:9.2f} {oq[j]:10.2f} | "
                 f"{cnt[j]:8d} {cntp[j]:9d}")
(HERE / "convscan.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
