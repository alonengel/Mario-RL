"""Data check of the physics assumption: while Mario falls, does holding A change the fall? For triples of consecutive
decisions (i-1, i, i+1) of one episode where Mario is airborne and descending at i and i+1 (state table, reliable feet),
compare the change of the per-decision fall (dy[i+1] - dy[i], rows) between decisions where the action at i held A and
where it did not, at the same current fall speed dy[i]. Both calls, x < 1300 (reliable detection).
Usage: python work/analysis/g1/g18_fall_physics.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, HA  # noqa: E402

rows = []
for call in (0, 1):
    d = load_call_data(call)
    tr = d["tr"]
    z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
    ep, st = tr["episode"], tr["step"]
    dy = z["dy"]
    desc = z["descending"].astype(bool)
    rel = z["mario_reliable"].astype(bool)
    act = tr["action"]
    xb = tr["x_before"]
    for i in range(1, len(ep) - 1):
        if ep[i + 1] != ep[i] or st[i + 1] != st[i] + 1 or xb[i] >= 1300:
            continue
        if desc[i] and desc[i + 1] and rel[i] and rel[i + 1] and np.isfinite(dy[i]) and np.isfinite(dy[i + 1]) \
                and z["mario_row_bottom"][i + 1] < 70:
            rows.append((call, dy[i], dy[i + 1] - dy[i], HA[act[i]], z["a_held_prev"][i]))
a = np.array(rows, dtype=float)
print(f"falling pairs: {len(a)} (call-1 rows duplicating call 0 included)")
for v in sorted(set(a[:, 1])):
    m = a[:, 1] == v
    if m.sum() < 8:
        continue
    for held in (1, 0):
        mm = m & (a[:, 3] == held)
        if mm.sum() >= 3:
            print(f"  dy now {v:+.0f} rows/decision, A held this decision={held}: n {mm.sum():3d}  mean change of dy {a[mm, 2].mean():+.2f}  (sd {a[mm, 2].std():.2f})")
