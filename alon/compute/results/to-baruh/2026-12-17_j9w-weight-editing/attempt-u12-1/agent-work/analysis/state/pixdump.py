"""Dev: print picture, background and residual around Mario for given trace rows.
Usage: python pixdump.py CALL ROW [ROW ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
sys.path.insert(0, str(HERE))
from util import load_call
from camlib import Panorama, R0

call = int(sys.argv[1])
rows = [int(a) for a in sys.argv[2:]]
res, tr = load_call(call)
z = dict(np.load(HERE / f"state_{call:03d}.npz"))
ep, xb, pic = tr["episode"], tr["x_before"], tr["picture"]
cam = z["camera_x"]
key = ep * 10**9 + cam * 10**4 + xb
_, u = np.unique(key, return_index=True)
pano = Panorama(int(cam.max() + 400)).build(pic, cam, xb, np.sort(u))
for i in rows:
    bg, exact, unst = pano.background(cam[i])
    jc = z["mario_col_pred"][i]
    c0, c1 = max(int(jc) - 6, 0), min(int(jc) + 8, 84)
    rc = z["mario_row_bottom"][i] if z["found"][i] else 70
    r0, r1 = max(rc - 12, R0), min(rc + 4, 84)
    print(f"row {i} ep {ep[i]} step {tr['step'][i]} x {xb[i]} cam {cam[i]} pred col {jc:.1f} found {z['found'][i]} "
          f"rows {z['mario_row_top'][i]}-{z['mario_row_bottom'][i]} mass {z['mario_mass'][i]:.0f}")
    print("   picture" + " " * (4 * (c1 - c0) - 7) + "   | residual (|pic-bg|, '.' < 10)")
    print("     " + "".join(f"{c:4d}" for c in range(c0, c1)) + "   |" + "".join(f"{c:4d}" for c in range(c0, c1)))
    for r in range(r0, r1):
        rr = np.abs(pic[i, r, c0:c1].astype(float) - bg[r - R0, c0:c1])
        print(f"{r:4d} " + "".join(f"{int(pic[i, r, c]):4d}" for c in range(c0, c1)) + "   |" +
              "".join(f"{int(v):4d}" if v >= 10 else "   ." for v in rr) + ("  *" if not exact[r - R0, c0:c1].all() else ""))
