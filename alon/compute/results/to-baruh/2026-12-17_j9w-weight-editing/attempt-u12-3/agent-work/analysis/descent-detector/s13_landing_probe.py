"""Landing-zone probe (synthetic, causal): identical real backgrounds (200 near-scroll stacks), Mario trajectories
(feet rows oldest -> newest, real speeds: fall 6-7 rows/decision, rise ~5-7):
  LD (late descent)  : [y-19, y-13, y-6, y] for y in 58, 62, 66, 70
  EU1..EU4 (ascent decisions 1-4, medians of real rows): [72,72,72,68] [72,72,68,61] [72,68,61,54] [68,61,54,49]
  G (standing/running on the ground): [72,72,72,72]
  MD (mid descent): [y-19, y-13, y-6, y] for y in 46, 52        LA (first ground row after landing): [53,59,66,72]
Per feature: probe effect (LD - EU) and (LD - G) as mean/p95real and sign consistency over backgrounds.
-> landing_probe.npz, s13_landing_probe.txt"""
import numpy as np

from auclib import OUT, load0
from probelib import PX, S_ALL, bg_frame, conv, paste, stack_index

d, t = load0()
idx, _v, _p = stack_index(t)
p95 = np.percentile(d["feat"][(d["m"] >= 100) & (d["m"] <= 125)], 95, axis=0) + 1e-3
near = np.flatnonzero((d["m"] >= 112) & (d["m"] <= 118))
rng = np.random.default_rng(13)
bgs = rng.choice(near, 200, replace=False)
TR = {f"LD{y}": [y - 19, y - 13, y - 6, y] for y in (58, 62, 66, 70)}
TR.update({"EU1": [72, 72, 72, 68], "EU2": [72, 72, 68, 61], "EU3": [72, 68, 61, 54], "EU4": [68, 61, 54, 49],
           "G": [72, 72, 72, 72], "MD46": [27, 33, 40, 46], "MD52": [33, 39, 46, 52], "LA": [53, 59, 66, 72]})
stacks = {k: [] for k in TR}
for j in bgs:
    r = d["rows"][j]
    fb = [bg_frame(S_ALL[idx[r, k]], t["picture"][idx[r, k]].astype(np.float32)) for k in range(4)]
    col = int(round(d["m"][j] / PX)) + 2
    for name, tr in TR.items():
        stacks[name].append(np.stack([np.clip(np.rint(paste(fb[k], tr[k], col)), 0, 255).astype(np.uint8)
                                      for k in range(4)]))
Fp = {k: conv(np.stack(v)) for k, v in stacks.items()}
LD = np.mean([Fp[f"LD{y}"] for y in (58, 62, 66, 70)], axis=0)
EU = np.mean([Fp[f"EU{a}"] for a in (1, 2, 3, 4)], axis=0)
G = Fp["G"]
eff_U = (LD - EU).mean(0) / p95
eff_G = (LD - G).mean(0) / p95
cons_U = (LD > EU).mean(0) + 0.5 * (LD == EU).mean(0)
cons_G = (LD > G).mean(0) + 0.5 * (LD == G).mean(0)
np.savez(OUT / "landing_probe.npz", eff_U=eff_U, eff_G=eff_G, cons_U=cons_U, cons_G=cons_G, bgs=bgs,
         **{k: v for k, v in Fp.items()})
lines = [f"landing probe: {len(bgs)} backgrounds; trajectories {TR}",
         f"max |effect LD-EU|/p95 {np.abs(eff_U).max():.3f}; features with |effect| > 0.1: {(np.abs(eff_U) > 0.1).sum()}; "
         f"with consistency >= 0.9 or <= 0.1: {((cons_U >= 0.9) | (cons_U <= 0.1)).sum()}",
         f"max |effect LD-G|/p95 {np.abs(eff_G).max():.3f}; features with |effect| > 0.1: {(np.abs(eff_G) > 0.1).sum()}"]
o = np.argsort(-np.abs(eff_U))[:20]
lines.append("top 20 features by |LD-EU| effect: f (c,r,k) effU consU effG consG")
for j in o:
    lines.append(f"  f{j:4d} (c{j // 49:2d},r{(j % 49) // 7},k{j % 7})  {eff_U[j]:+.3f} {cons_U[j]:.2f}   {eff_G[j]:+.3f} {cons_G[j]:.2f}")
(OUT / "s13_landing_probe.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
