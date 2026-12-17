"""Real far-left cameras at the pipe-4 base versus the camera-offset probe.
Lists every recorded row at x 880-899 with camera <= 773 (calls 0-3): recorded pre139 (a real state at that camera)
and, for comparison, the probe values of the same row shifted by k = -2..+3 columns.
Usage: python work/analysis/critic/c27_real_vs_shift.py"""
import numpy as np

from crlib import HERE, load

S = {k: dict(np.load(HERE / f"camscan_{k:+d}.npz")) for k in (-2, -1, 0, 1, 2, 3)}
call, idx = S[0]["call"], S[0]["idx"]
D = {c: load(c) for c in (0, 1, 2, 3)}
for c in (0, 1, 2, 3):
    d = D[c]
    m = np.flatnonzero((d["x_before"] >= 880) & (d["x_before"] < 900) & (d["camera_x"] <= 773))
    for i in m:
        j = np.flatnonzero((call == c) & (idx == i))
        st = "gnd" if d["on_ground"][i] else ("asc" if d["ascending"][i] else ("desc" if d["descending"][i] else "air"))
        probe = " ".join(f"k{k:+d}:{S[k]['pre'][j[0], 139]:6.2f}" for k in S) if len(j) else "(stuck row, not scanned)"
        print(f"c{c} ep{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]} cam {d['camera_x'][i]} sx "
              f"{d['mario_screen_x'][i]} {st:4s} feet{d['mario_row_bottom'][i]:3d} pre139 {d['pre2'][i, 139]:6.2f} | {probe}")
