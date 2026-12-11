import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
t = dict(np.load(ROOT / "log/calls/000/trace.npz"))
for row in [int(a) for a in sys.argv[1:]]:
    p = t["picture"][row].astype(int)
    print(f"row {row} x {t['x_before'][row]}: per-column min over picture rows 66-72 (cols 40..83)")
    print("   " + " ".join(f"{c:3d}" for c in range(40, 84)))
    print("   " + " ".join(f"{v:3d}" for v in p[66:73, 40:84].min(0)))
    print("  row72:" + " ".join(f"{v:3d}" for v in p[72, 40:84]))
