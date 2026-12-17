"""Search the 3136 conv features (input of Linear 7; float16 cache) for selective detectors of
  GN: Mario on the ground with the pit-1 edge 0-14 px ahead (x 1090-1104)
  GM: Mario on the ground 15-54 px before the edge (x 1050-1089)
against the same x range in the air (AN / AM) and all other rebuilt rows of both calls (REST, split LOW/MID/HIGH).
Statistics only (percentiles); prints the best features by a separation margin. python work/analysis/pit1/p15_feat.py"""
import numpy as np

from p5_groups import D
from pitcommon import ROOT
from pitcommon2 import H

feats, xs, phs, regs, calls = [], [], [], [], []
for call in (1, 0):
    z = np.load(ROOT / "work" / "cache" / f"feat_{call:03d}.npz")
    rows, f = z["rows"], z["feat"]
    Hc = H(call)
    assert (Hc["rows"] == rows).all()
    d = D(call)
    keep = np.ones(len(rows), bool)
    if call == 0:
        keep &= d["ep"][rows] != 9
    qmax = Hc["q"].max(1)
    feats.append(f[keep])
    xs.append(d["x"][rows][keep])
    phs.append(d["phase"][rows][keep])
    regs.append(np.where(qmax <= 5, 0, np.where(qmax <= 50, 1, 2))[keep])
    calls.append(np.full(keep.sum(), call))
F = np.concatenate(feats)
x, ph, reg = np.concatenate(xs), np.concatenate(phs), np.concatenate(regs)
G = ph == "G"
AIR = np.isin(ph, ["U", "D", "A"])
GN = G & (x >= 1090) & (x <= 1104)
GM = G & (x >= 1050) & (x < 1090)
AN = AIR & (x >= 1090) & (x <= 1110)
AM = AIR & (x >= 1050) & (x < 1090)
REG = (x >= 940) & (x <= 1160)
REST = ~REG
print("group sizes: GN", GN.sum(), "GM", GM.sum(), "AN", AN.sum(), "AM", AM.sum(), "REST", REST.sum(),
      "(LOW/MID/HIGH", [(REST & (reg == k)).sum() for k in range(3)], ")")


def report(target, others, name, top=12):
    T = F[target].astype(np.float32)
    lo = np.percentile(T, 10, axis=0)
    hi_parts = {}
    for k, m in others.items():
        O = F[m].astype(np.float32)
        hi_parts[k] = np.percentile(O, 99, axis=0) if m.sum() > 200 else O.max(0)
    hi = np.max(np.stack(list(hi_parts.values())), axis=0)
    frac = (T > hi[None, :]).mean(0)
    frac[T.mean(0) <= 0] = -1
    o = np.argsort(-frac)[:top]
    print(f"\n{name}: best features by fraction of target rows above max(other groups' p99 / max); n={len(T)}")
    for j in o:
        c, rr, cc = j // 49, (j % 49) // 7, j % 7
        print(f"  f{j:4d} (ch {c:2d}, grid r{rr} c{cc}): frac {frac[j]:.2f}  target p10 {lo[j]:6.2f} mean {T[:, j].mean():6.2f} | "
              + " ".join(f"{k} {v[j]:6.2f}" for k, v in hi_parts.items()))


others_N = {"AN": AN, "AM": AM, "GM": GM, "RESTlow": REST & (reg == 0), "RESTmid": REST & (reg == 1),
            "RESThigh": REST & (reg == 2)}
report(GN, others_N, "GN (ground, edge 0-14 px ahead)")
others_M = {"AN": AN, "AM": AM, "GN": GN, "RESTlow": REST & (reg == 0), "RESTmid": REST & (reg == 1),
            "RESThigh": REST & (reg == 2)}
report(GM, others_M, "GM (ground, edge 15-54 px ahead)")
# relaxed: ignore the other ground group (a detector for 'ground within 54 px of the edge')
GNM = GN | GM
others_NM = {"AN": AN, "AM": AM, "RESTlow": REST & (reg == 0), "RESTmid": REST & (reg == 1), "RESThigh": REST & (reg == 2)}
report(GNM, others_NM, "GN+GM (ground, edge 0-54 px ahead)")
np.savez("work/analysis/pit1/p15_groups.npz", x=x, ph=ph, reg=reg)
