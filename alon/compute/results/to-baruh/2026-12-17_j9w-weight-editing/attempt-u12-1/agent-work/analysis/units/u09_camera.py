"""Are the 'stuck' units (349, 322, 367, ...) detectors of the camera view at ~611 (pipe 2 at the left edge, pipe 3
mid-screen) or of 'no progress'? Camera positions of stuck rows, and S-unit activity in playing rows with the same view.
Usage: python work/analysis/units/u09_camera.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
q = tr["q"].max(1)
h = tr["hidden"].astype(np.float32)
cam, x = z["camera_x"], z["x_before"]
st = q < 5
S = [349, 322, 367, 432, 379, 137, 463, 244]
print("stuck rows camera histogram:", np.histogram(cam[st], bins=[0, 500, 590, 600, 605, 610, 615, 620, 640, 700, 760, 800, 900, 2000]))
print("stuck rows: mario_screen_x percentiles 5/25/50/75/95:", np.percentile(z["mario_screen_x"][st], [5, 25, 50, 75, 95]))
print("stuck rows: x_before percentiles 5/25/50/75/95:", np.percentile(x[st], [5, 25, 50, 75, 95]))
for lo, hi in [(560, 595), (595, 630), (630, 700), (700, 760), (760, 800), (800, 830)]:
    for name, m0 in (("playing", ~st), ("stuck", st)):
        m = (cam >= lo) & (cam < hi) & m0
        if m.sum() == 0:
            continue
        print(f"cam {lo}-{hi} {name:7s} rows {m.sum():5d} qmax med {np.median(q[m]):6.1f} | " +
              " ".join(f"u{u} {h[m, u].mean():5.2f}" for u in S))
# playing rows with camera 600-625 split by horizontal motion
m = (cam >= 600) & (cam < 625) & ~st
dxp = np.nan_to_num(z["dx_prev"], nan=0)
for name, mm in (("moving right", m & (dxp > 0)), ("not moving right", m & (dxp <= 0))):
    print(f"playing, cam 600-625, {name}: {mm.sum()} rows | " + " ".join(f"u{u} {h[mm, u].mean():5.2f}" for u in S))
for e in [9, 2, 12, 17, 26, 5, 10, 18, 20, 21]:
    mm = np.flatnonzero((tr["episode"] == e) & (x >= 600) & (x <= 760))
    if len(mm) == 0:
        continue
    print(f"ep {e:2d}: rows {len(mm):4d} x {x[mm].min()}-{x[mm].max()} cam {cam[mm].min()}-{cam[mm].max()} stuck {int(st[mm].sum())} | "
          f"max u349 {h[mm, 349].max():.1f} u322 {h[mm, 322].max():.1f} | mean u349 when cam<600 {h[mm[cam[mm] < 600], 349].mean() if (cam[mm] < 600).any() else float('nan'):.2f}")
