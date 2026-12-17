"""Statistics only: where does a unit fire? For each unit given, per x bin (both calls, valid rows, try1 network):
rows, fraction active (>0), mean and max activation, split by on-ground / airborne, plus the max over stuck rows.
Usage: python work/analysis/g1/g04_unit_profile.py U[,U...] [BIN]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

units = [int(u) for u in sys.argv[1].split(",")]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 25
for u in units:
    print(f"=== unit {u}")
    for call in (0, 1):
        res, tr = load_call(call)
        z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
        c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
        r = c["rows"]
        h = c["H1"][:, u]
        x = tr["x_before"][r]
        g = z["on_ground"][r].astype(bool)
        a = z["airborne"][r].astype(bool)
        stuck = c["Q1"].max(1) < 5
        print(f" call {call}: active in {(h > 0).mean()*100:.1f}% of rows; stuck rows max {h[stuck].max() if stuck.any() else 0:.1f}")
        lines = []
        for lo in range(0, int(x.max()) + B, B):
            m = (x >= lo) & (x < lo + B) & ~stuck
            if m.sum() == 0:
                continue
            mg, ma = m & g, m & a
            s = f"  x {lo:4d}-{lo+B:4d} n {m.sum():4d} act {(h[m]>0).mean():.2f} mean {h[m].mean():5.1f} max {h[m].max():5.1f}"
            s += f" | gnd n {mg.sum():3d} mean {h[mg].mean() if mg.any() else 0:5.1f} max {h[mg].max() if mg.any() else 0:5.1f}"
            s += f" | air n {ma.sum():3d} mean {h[ma].mean() if ma.any() else 0:5.1f} max {h[ma].max() if ma.any() else 0:5.1f}"
            if h[m].max() > 0:
                lines.append(s)
        print("\n".join(lines))
