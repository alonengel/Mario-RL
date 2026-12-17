"""For chosen units: activation in the APEX23 rows (g09) and where else (call, x zone, ground/air, rising/falling) the
unit reaches the APEX23 range. Recorded hidden values, calls 0-3.
Usage: python work/analysis/gap23/g10_unit_where.py U [U ...] [--thr T]"""
import sys
import numpy as np
from g23lib import load, HERE

args = sys.argv[1:]
thr = None
if "--thr" in args:
    k = args.index("--thr")
    thr = float(args[k + 1])
    args = args[:k] + args[k + 2:]
units = [int(a) for a in args]
A = dict(np.load(HERE / "apex_sets.npz"))
data = []
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    data.append((call, tr, z, A[f"apex_{call}"]))
ZONES = [(0, 200, "start"), (200, 420, "G1/bricks"), (420, 596, "pipe1-2"), (596, 641, "over/on p2"), (641, 736, "gap23"),
         (736, 900, "p3-gap34"), (900, 1100, "p4-pit1"), (1100, 1300, "pit1-blocks"), (1300, 1450, "pit2"), (1450, 4000, "late")]
for u in units:
    ap = np.concatenate([tr["hidden"][a, u].astype(np.float32) for c, tr, z, a in data])
    t = thr if thr is not None else float(np.quantile(ap, 0.05))
    print(f"unit {u}: APEX23 n {len(ap)} min {ap.min():.2f} p5 {np.quantile(ap, .05):.2f} p25 {np.quantile(ap, .25):.2f} "
          f"median {np.median(ap):.2f} max {ap.max():.2f};  rows outside APEX23 with h > {t:.2f}:")
    for c, tr, z, a in data:
        h = tr["hidden"][:, u].astype(np.float32)
        xb = tr["x_before"]
        air = z["airborne"].astype(bool)
        sel = (~a) & (h > t)
        parts = []
        for lo, hi, name in ZONES:
            mz = sel & (xb >= lo) & (xb < hi)
            if mz.any():
                parts.append(f"{name}:{mz.sum()}(air {int((mz & air).sum())}, max {h[mz].max():.1f})")
        print(f"   call {c}: {sel.sum():5d} rows  " + "  ".join(parts))
