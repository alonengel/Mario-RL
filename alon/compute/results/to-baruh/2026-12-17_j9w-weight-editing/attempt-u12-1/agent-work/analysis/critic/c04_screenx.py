"""How much does Mario's screen position (x_before - camera_x) vary between games at the same level x?
This sets the realistic range of a 'camera alignment' shift. Uses the state tables of calls 0-3, all rows.
Usage: python work/analysis/critic/c04_screenx.py"""
import numpy as np

from crlib import ROOT, ZONES

for call in (0, 1, 2, 3):
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    x, sx = z["x_before"], z["mario_screen_x"]
    print(f"call {call}: rows {len(x)}")
    for name, lo, hi in ZONES:
        m = (x >= lo) & (x < hi) & ~z["at_left_edge"]
        if m.sum() < 5:
            continue
        cam_phase = z["camera_x"][m] % 64
        print(f"  {name:8s} n {m.sum():5d} screen x: q05 {np.quantile(sx[m], .05):6.1f} q50 {np.median(sx[m]):6.1f} "
              f"q95 {np.quantile(sx[m], .95):6.1f}  (screen px; 3.05 px = 1 picture column); camera%64 distinct "
              f"{len(np.unique(cam_phase))}")
