"""Unit 139 (source of unit 10, threshold 12) beyond the first Goomba: distribution of pre139 by zone in calls 0-4 and
the top rows beyond x 1560 (the late level, ?-blocks at x 1696-1711, 1744-1759 and 1792-1807), with state and action.
Also writes a picture sheet of the top late rows (img/u139_late.png: the 4 frames of each observation, 3x).
Usage: python work/analysis/critic2/k11_u139_late.py"""
import numpy as np

from k00_lib import load, SH, ZNAMES, state_str, HERE, write_png, montage, obs_for

top = []
for call in range(5):
    d = load(call)
    pre = d["pre3"][:, 139].astype(np.float64)
    print(f"call {call}: " + "; ".join(
        f"{ZNAMES[z]} max {pre[d['zone'] == z].max():.2f}" for z in range(len(ZNAMES)) if (d["zone"] == z).any()))
    for i in np.flatnonzero((d["x_before"] >= 1560) & (pre > 8)):
        top.append((pre[i], call, i, d))
top.sort(key=lambda t: -t[0])
print("\nrows beyond x 1560 with pre139 > 8:")
imgs = []
for p, call, i, d in top[:12]:
    print(f"  call {call} e{d['episode'][i]} s{d['step'][i]} x{d['x_before'][i]} {state_str(d, i)} ft{d['mario_row_bottom'][i]} "
          f"Ap{d['a_held_prev'][i]} pre139 {p:.2f} rec {SH[d['action'][i]]}{'*' if d['random'][i] else ''}")
for p, call, i, d in top[:4]:
    o = obs_for(d["tr"], np.array([d["rows"][i]]))[0]
    imgs.extend(list(o))
if imgs:
    write_png(HERE / "img" / "u139_late.png", montage(imgs, cols=4, scale=3))
    print("wrote img/u139_late.png (rows = the top 4 late rows above, 4 frames each, oldest first)")
