"""(a) Descriptive ROC points (no threshold is chosen here): fraction of late-DOWN / LAND / all-DOWN / GROUND rows above
the threshold that lets a given fraction of early-UP rows (ascent decisions 1-4) through, for the detector
pre-activation and for the best single conv feature for the same contrast. Call 000, near-scroll and m > 0.
(b) Call-001 pipe-base rows where unit 3 fires: try1's best non-A action and the R+A+B margin over it.
-> s20_roc.txt"""
import numpy as np

from auclib import HAS_A, NAMES, OUT, ROOT, load0, load_trace

d, t = load0()
z = np.load(OUT / "det_act_000.npz")["z"]
lz = np.load(OUT / "landing_zone.npz")
asc = np.load(OUT / "phase_index.npz")["asc"]
ph, y, m, land, F = d["phase"], d["y"], d["m"], d["land"], d["feat"]
lines = []


def P(s=""):
    lines.append(s)
    print(s)


fbest = int(np.argmax(np.maximum(lz["aU"], 1 - lz["aU"])))
sgn = 1.0 if lz["aU"][fbest] > 0.5 else -1.0
P(f"best single feature for late DOWN vs early UP (near scroll): f{fbest} (c{fbest // 49},r{(fbest % 49) // 7},k{fbest % 7}),"
  f" AUC {max(lz['aU'][fbest], 1 - lz['aU'][fbest]):.3f}, sign {sgn:+.0f}")
for tag, base in (("near-scroll m 100..125", (m >= 100) & (m <= 125)), ("all m > 0", m > 0)):
    eU = base & (ph == 1) & (asc >= 1) & (asc <= 4)
    groups = {"late DOWN feet>=58": base & (ph == 2) & (y >= 58), "LAND": base & land & (ph == 2),
              "all DOWN": base & (ph == 2), "GROUND": base & (ph == 0), "UP asc>=5": base & (ph == 1) & (asc >= 5)}
    for sname, s in (("detector", z), (f"single f{fbest}", sgn * F[:, fbest])):
        P(f"\n[{tag}] {sname}: fraction of rows above the threshold that passes x% of early-UP rows (n={eU.sum()})")
        P("   early-UP pass  " + "  ".join(f"{k:>18s}" for k in groups))
        for fpr in (0.01, 0.025, 0.05, 0.10, 0.20, 0.30):
            th = np.quantile(s[eU], 1 - fpr)
            P(f"   {100 * fpr:5.1f}%        " + "  ".join(f"{(s[g] > th).mean():18.3f}" for g in groups.values()))
# (b)
t1, _ = load_trace(1)
fz = np.load(OUT / "flips_001.npz")
rows1, h3 = fz["rows"], fz["h3"]
x1 = t1["x_before"][rows1]
q1 = t1["q"][rows1].astype(np.float64)
pb = (np.min(np.abs(x1[:, None] - np.array([594, 722, 898])[None]), axis=1) <= 6) & (h3 > 0)
nonA = ~HAS_A
best_nonA = np.where(nonA[None], q1, -np.inf).argmax(1)
marg = q1[:, 4] - q1[np.arange(len(q1)), best_nonA]
P(f"\n(b) call 001: rows within 6 px of a pipe block point with unit 3 firing: {pb.sum()} (h3 median {np.median(h3[pb]):.2f});"
  f" try1 argmax there: " + str({NAMES[k]: int(v) for k, v in zip(*np.unique(q1[pb].argmax(1), return_counts=True))}))
P("    try1 best non-A action there: " + str({NAMES[k]: int(v) for k, v in zip(*np.unique(best_nonA[pb], return_counts=True))})
  + f"; R+A+B minus best non-A: median {np.median(marg[pb]):.2f}, p10 {np.percentile(marg[pb], 10):.2f}, p90 "
  f"{np.percentile(marg[pb], 90):.2f}")
P("    unit-3 firing rate in call 001 by situation: pipe-base rows " + f"{(h3[(np.min(np.abs(x1[:, None] - np.array([594, 722, 898])[None]), axis=1) <= 6)] > 0).mean():.3f}"
  + f", all other rows {(h3[~(np.min(np.abs(x1[:, None] - np.array([594, 722, 898])[None]), axis=1) <= 6)] > 0).mean():.3f}")
(OUT / "s20_roc.txt").write_text("\n".join(lines), encoding="utf-8")
