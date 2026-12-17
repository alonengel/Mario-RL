"""Overview of the late level (x > 1000) in calls 0 and 1: which episodes get there, how many rows, cameras.
Usage: python work/analysis/late/l01_overview.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

for call in (0, 1):
    res, tr = load_call(call)
    z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
    ep, xb = tr["episode"], tr["x_before"]
    print(f"=== call {call}: {len(ep)} rows")
    for e in range(30):
        r = res["episodes"][e]
        m = np.flatnonzero(ep == e)
        late = m[xb[m] > 1000]
        if r["max_x"] < 1000:
            continue
        cam = z["camera_x"][m]
        print(f" ep {e:2d} max {r['max_x']:4d} len {r['length']:4d} start {r['start_steps']:2d} end {r['end']:10s} rows {len(m)} "
              f"late rows {len(late)} first late step {tr['step'][late[0]] if len(late) else -1} "
              f"cam range late {cam[xb[m] > 1000].min() if len(late) else -1}-{cam.max()} found {z['found'][late].mean():.2f} "
              f"reliable {z['mario_reliable'][late].mean():.2f} random late {tr['random'][late].sum()}")
