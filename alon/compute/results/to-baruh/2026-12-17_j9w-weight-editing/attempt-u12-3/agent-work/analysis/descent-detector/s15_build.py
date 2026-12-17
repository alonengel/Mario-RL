"""Hand-assemble ONE late-descent detector unit (recruiting dead unit 3). The rule is fixed before looking at results:
 1. candidate cells: grid rows 2..6, grid cols 1..4 (where Mario is during the last part of a descent and the first
    ascent decisions while at the scroll column);
 2. direction s = sign of the CAUSAL synthetic effect LD - EU (s13 landing probe: identical backgrounds, only Mario's
    trajectory differs);
 3. keep a feature only if (probe) its sign is consistent in >= 85% of backgrounds for LD vs EU and >= 60% for LD vs G,
    and (real call-000 near-scroll rows, s11) AUC(late DOWN vs early UP) >= 0.55 and AUC(late DOWN vs GROUND) >= 0.50
    in direction s;
 4. take at most 20, ordered by the real AUC vs early UP;
 5. weight = s / p95 (p95 of the feature over real near-scroll rows), i.e. +-1 per feature in units of its typical size;
 6. bias = -(97.5th percentile of the weighted sum over call-000 early-UP rows (ascent decisions 1-4, m > 0)), so the
    unit stays silent in ~97.5% of early ascent rows.
Saves det_w7row.npy (3136,), det_b7.npy (), det_feats.npy, det_info.txt."""
import numpy as np

from auclib import OUT, load0

d, t = load0()
F, ph, y, m = d["feat"], d["phase"], d["y"], d["m"]
lp = np.load(OUT / "landing_probe.npz")
lz = np.load(OUT / "landing_zone.npz")
pi = np.load(OUT / "phase_index.npz")
asc = pi["asc"]
p95 = np.percentile(F[(m >= 100) & (m <= 125)], 95, axis=0) + 1e-3
cand = [c * 49 + r * 7 + k for c in range(64) for r in range(2, 7) for k in range(1, 5)]
sel = []
for f in cand:
    s = 1.0 if lp["eff_U"][f] > 0 else -1.0
    cU = lp["cons_U"][f] if s > 0 else 1 - lp["cons_U"][f]
    cG = lp["cons_G"][f] if s > 0 else 1 - lp["cons_G"][f]
    aU = lz["aU"][f] if s > 0 else 1 - lz["aU"][f]
    aG = lz["aG"][f] if s > 0 else 1 - lz["aG"][f]
    if cU >= 0.85 and cG >= 0.60 and aU >= 0.55 and aG >= 0.50:
        sel.append((aU, f, s, cU, cG, aG))
sel.sort(reverse=True)
print(f"features passing the rule: {len(sel)}; using {min(20, len(sel))}")
sel = sel[:20]
w = np.zeros(3136, np.float32)
lines = ["selected features (f, channel, row, col, sign, probe consistency LD-EU / LD-G, real AUC lateD-earlyU / lateD-G, p95):"]
for aU, f, s, cU, cG, aG in sel:
    w[f] = s / p95[f]
    lines.append(f"  f{f:4d} (c{f // 49:2d},r{(f % 49) // 7},k{f % 7}) {'+' if s > 0 else '-'}  {cU:.2f}/{cG:.2f}   {aU:.3f}/{aG:.3f}   p95 {p95[f]:.3f}")
pre0 = F @ w
earlyU = (ph == 1) & (asc >= 1) & (asc <= 4) & (m > 0)
theta = np.percentile(pre0[earlyU], 97.5)
b = np.float32(-theta)
lines.append(f"weighted-sum distribution: early UP (asc 1-4, m>0, n={earlyU.sum()}) p50 {np.median(pre0[earlyU]):.3f} "
             f"p97.5 {theta:.3f}; late DOWN (feet>=58, m>0) p50 {np.median(pre0[(ph == 2) & (y >= 58) & (m > 0)]):.3f}; "
             f"GROUND (m>0) p50 {np.median(pre0[(ph == 0) & (m > 0)]):.3f}")
lines.append(f"bias = {b:.4f}")
np.save(OUT / "det_w7row.npy", w)
np.save(OUT / "det_b7.npy", np.array(b, np.float32))
np.save(OUT / "det_feats.npy", np.array([f for _, f, *_ in sel]))
(OUT / "det_info.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
