"""The contrast that matters for the A-trap: late descent / landing (DOWN rows with feet 58..72, incl. LAND) vs early
ascent (UP rows that are the 1st-4th picture of an ascent run) vs GROUND rows on the main ground (feet 70..73).
Near-scroll rows (m 100..125), and separately all rows with m > 0 (not pinned at the left edge).
Per feature AUC(lateD > earlyU) and AUC(lateD > GROUND); per-channel mean profiles down grid cols 2-3.
Statistics only. -> s11_landing_zone.txt, landing_zone.npz"""
import numpy as np

from auclib import OUT, auc, load0

d, t = load0()
F, ph, y, m, ep = d["feat"], d["phase"], d["y"], d["m"], d["ep"]
n = len(ph)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


# ascent index: position of an UP row inside its UP run (1 = first UP picture after take-off)
same_prev = np.r_[False, (ep[1:] == ep[:-1]) & (np.diff(d["rows"]) == 1)]
asc = np.zeros(n, int)
for i in range(n):
    if ph[i] == 1:
        asc[i] = asc[i - 1] + 1 if (same_prev[i] and ph[i - 1] == 1) else 1
desc = np.zeros(n, int)
for i in range(n):
    if ph[i] == 2:
        desc[i] = desc[i - 1] + 1 if (same_prev[i] and ph[i - 1] == 2) else 1
np.savez(OUT / "phase_index.npz", asc=asc, desc=desc)
ALIVE = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
for tag, base in (("near-scroll m 100..125", (m >= 100) & (m <= 125)), ("all rows with m > 0", m > 0)):
    lateD = base & (ph == 2) & (y >= 58)
    earlyU = base & (ph == 1) & (asc >= 1) & (asc <= 4)
    G = base & (ph == 0) & (y >= 70)
    P(f"=== {tag}: late DOWN (feet>=58) {lateD.sum()} [of which LAND {(lateD & d['land']).sum()}], early UP (asc 1-4) "
      f"{earlyU.sum()}, GROUND feet>=70 {G.sum()}")
    P("    early-UP feet rows by ascent index: " + ", ".join(
        f"a{a}: median {np.median(y[earlyU & (asc == a)]):.0f} (n{(earlyU & (asc == a)).sum()})" for a in range(1, 5)))
    P("    late-DOWN feet rows: p10/50/90 " + " ".join(f"{v:.0f}" for v in np.percentile(y[lateD], [10, 50, 90])))
    aU = auc(F[lateD], F[earlyU])
    aG = auc(F[lateD], F[G])
    both = np.minimum(aU, aG)
    both_neg = np.minimum(1 - aU, 1 - aG)
    P(f"    best AUC(lateD>earlyU) {aU.max():.3f} (f{aU.argmax()}), worst {aU.min():.3f} (f{aU.argmin()}); "
      f"best AUC(lateD>G) {aG.max():.3f}, worst {aG.min():.3f}")
    P(f"    features with BOTH AUCs >= 0.70: {(both >= 0.70).sum()}, >= 0.75: {(both >= 0.75).sum()}, >= 0.8: {(both >= 0.8).sum()};"
      f" both <= 0.30: {(both_neg >= 0.70).sum()}, <= 0.25: {(both_neg >= 0.75).sum()}")
    o = np.argsort(-np.maximum(both, both_neg))[:16]
    P("    top features separating late DOWN from both early UP and GROUND (same direction):")
    for j in o:
        c, r, k = j // 49, (j % 49) // 7, j % 7
        P(f"      f{j:4d} (c{c:2d},r{r},k{k})  AUC vs earlyU {aU[j]:.3f}  vs G {aG[j]:.3f}   mean lateD {F[lateD, j].mean():.2f}"
          f"  earlyU {F[earlyU, j].mean():.2f}  G {F[G, j].mean():.2f}")
    if tag.startswith("near"):
        np.savez(OUT / "landing_zone.npz", aU=aU, aG=aG)
        P("    per channel, AUC(lateD>earlyU) down grid col 3 (rows r0..r6) | col 2:")
        for c in ALIVE:
            P(f"      ch {c:2d}: " + " ".join(f"{aU[c * 49 + r * 7 + 3]:.2f}" for r in range(7)) + " | "
              + " ".join(f"{aU[c * 49 + r * 7 + 2]:.2f}" for r in range(7)))
(OUT / "s11_landing_zone.txt").write_text("\n".join(lines), encoding="utf-8")
