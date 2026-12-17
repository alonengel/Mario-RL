"""Where along the level does each alive unit fire? Calls 000 + 001 pooled (exact hidden), HIGH-regime rows only
(recorded Qmax > 50, so the stuck/edge loops do not dominate). For each unit: mean activation per x-bin (50 px),
and the 'late-zone specificity' = mean in a zone / mean over all HIGH rows outside x 1140-1560.
Zones: BRICK x 1140-1300, PIT2 x 1300-1445, GPAIR x 1445-1560, P4 x 840-905 (all HIGH rows)."""
import numpy as np

from lz_common import HERE, ROOT, exact_hidden, load_trace

H, X, QM, CALL = [], [], [], []
for call in (0, 1):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h, q = z["rows"], z["h"], z["q"]
    else:
        rows, h, q = exact_hidden(1)
    H.append(h.astype(np.float32)); X.append(t["x_before"][rows]); QM.append(q.max(1)); CALL.append(np.full(len(rows), call))
H = np.concatenate(H); X = np.concatenate(X); QM = np.concatenate(QM); CALL = np.concatenate(CALL)
hi = QM > 50
alive = np.flatnonzero((H > 0).any(0))
print("alive units (calls 000+001):", len(alive))
zones = {"BRICK": (1140, 1300), "PIT2": (1300, 1445), "GPAIR": (1445, 1560), "P4": (840, 905)}
out = hi & ~((X >= 1140) & (X < 1560))
print("HIGH rows:", int(hi.sum()), " outside late zones:", int(out.sum()),
      " in zones:", {k: int((hi & (X >= a) & (X < b)).sum()) for k, (a, b) in zones.items()})
rows_txt = []
for u in alive:
    base = H[out, u].mean()
    fz = {k: H[hi & (X >= a) & (X < b), u].mean() for k, (a, b) in zones.items()}
    rows_txt.append((u, base, fz))
print("\nunit | mean HIGH outside | BRICK  PIT2  GPAIR  P4 | ratio BRICK PIT2 GPAIR (to outside)")
for u, base, fz in sorted(rows_txt, key=lambda r: -max(r[2]["BRICK"], r[2]["PIT2"], r[2]["GPAIR"]) / (r[1] + 1.0)):
    rr = [fz[k] / (base + 1.0) for k in ("BRICK", "PIT2", "GPAIR")]
    if max(fz["BRICK"], fz["PIT2"], fz["GPAIR"]) < 2:
        continue
    print(f"{u:4d} | {base:6.2f} | {fz['BRICK']:5.1f} {fz['PIT2']:5.1f} {fz['GPAIR']:5.1f} {fz['P4']:5.1f} | "
          + " ".join(f"{v:5.2f}" for v in rr))
# x-profile table for the most late-specific units
bins = np.arange(0, 1601, 50)
sel = [r[0] for r in sorted(rows_txt, key=lambda r: -max(r[2]["BRICK"], r[2]["PIT2"], r[2]["GPAIR"]) / (r[1] + 1.0))[:24]]
print("\nx-profile (mean activation, HIGH rows) for the 24 most late-zone-specific units; bins of 50 px")
print("bin  n   " + " ".join(f"{u:5d}" for u in sel))
for a, b in zip(bins[:-1], bins[1:]):
    m = hi & (X >= a) & (X < b)
    if m.sum() < 5:
        continue
    print(f"{a:4d} {int(m.sum()):4d} " + " ".join(f"{H[m, u].mean():5.1f}" for u in sel))
np.savez(HERE / "pooled_hidden.npz", H=H, X=X, QM=QM, CALL=CALL)
