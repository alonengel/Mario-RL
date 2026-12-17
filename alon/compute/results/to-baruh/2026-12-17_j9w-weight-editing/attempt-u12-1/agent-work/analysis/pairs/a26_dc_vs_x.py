"""How well does Mario's x predict the first Goomba's distance in the post-pit-2 zone? Residual of the detected dc1
against dc1 = 38 - 1.21 * (x - 1498) for every arrival row at x 1440-1515 (ground and air), per game.
Usage: python work/analysis/pairs/a26_dc_vs_x.py"""
import numpy as np
from pairrows import pair_rows, ARR

allr = []
for call in range(4):
    p = pair_rows(call, zone_only=True)
    for e in ARR[call]:
        m = np.flatnonzero((p["ep"] == e) & (p["x"] >= 1440) & (p["x"] <= 1515) & np.isfinite(p["dc1"]))
        res = p["dc1"][m] - (38 - 1.21 * (p["x"][m] - 1498))
        allr += list(res)
        print(f"c{call} e{e:2d}: n {len(m):2d} residuals " + " ".join(f"{v:+.0f}" for v in res))
allr = np.array(allr)
print(f"all: n {len(allr)}, median {np.median(allr):+.1f}, |res| p50 {np.percentile(np.abs(allr), 50):.1f}, "
      f"p90 {np.percentile(np.abs(allr), 90):.1f}, max {np.abs(allr).max():.1f}")
