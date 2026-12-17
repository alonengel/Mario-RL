"""Compact x-profile matrix (mean activation per 50-px bin, all rows; and non-stuck rows) for the atlas units."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
stats = json.loads((HERE / "stats.json").read_text())
UNITS = [446, 463, 322, 379, 93, 313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37, 189, 153, 228, 397, 421, 139]
x0s = sorted({b["x0"] for u in UNITS for b in stats[str(u)]["xbins"]})
lines = []
for key, title in [("mean", "ALL rows"), ("mean_nonstuck", "NON-STUCK rows")]:
    lines.append(f"\nmean activation per x bin ({title}); columns = bin start x")
    lines.append("unit " + "".join(f"{x0:>5d}" for x0 in x0s))
    for u in UNITS:
        d = {b["x0"]: b[key] for b in stats[str(u)]["xbins"]}
        lines.append(f"{u:4d} " + "".join(f"{d.get(x0, float('nan')):5.1f}" for x0 in x0s))
lines.append("\nrows per bin: " + " ".join(f"{b['x0']}:{b['n']}({b['n_stuck']})" for b in stats["446"]["xbins"]))
(HERE / "xmatrix.txt").write_text("\n".join(lines))
print("\n".join(lines))
