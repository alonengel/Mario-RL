"""Unit 10 (relu(pre139 - 12) -> R+B +2.0) at the pipe-4 base under plausible camera offsets (camscan k=+1..+3).
Lists every row of calls 0-3 in x 850-950 where some k makes pre139 exceed 12, with the state, the screen x after the
offset, pre139 per k, and try2's greedy with / without unit 10 for that k. Also shows whether the firing persists over
consecutive decisions of the same game (a base wait would then turn into R+B forever).
Writes img/u10_p4_examples.png (newest frame unshifted | k=+2 | k=+3 for up to 4 rows).
Usage: python work/analysis/critic/c13_u10_p4.py"""
import numpy as np

from crlib import HERE, load, nets, obs_for, ZNAMES, SH, shift_cols, write_png, montage

w = nets()["try2"]
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
S = {k: dict(np.load(HERE / f"camscan_{k:+d}.npz")) for k in (-3, -2, -1, 0, 1, 2, 3)}
call, idx = S[0]["call"], S[0]["idx"]
D = {c: load(c) for c in (0, 1, 2, 3)}
x = np.concatenate([D[c]["x_before"][idx[call == c]] for c in (0, 1, 2, 3)])
P = {k: S[k]["pre"][:, 139] for k in S}
fire_any = np.zeros(len(x), bool)
for k in (1, 2, 3):
    fire_any |= P[k] > 12
sel = np.flatnonzero(fire_any & (x >= 850) & (x < 950))
print(f"rows in x 850-950 with pre139 > 12 for some k in +1..+3: {len(sel)}")
imgs = []
for j in sel:
    c, i = int(call[j]), int(idx[j])
    d = D[c]
    st = "gnd" if d["on_ground"][i] else ("asc" if d["ascending"][i] else ("desc" if d["descending"][i] else "air"))
    parts = []
    for k in (0, 1, 2, 3):
        p = S[k]["pre"][j].astype(np.float64)
        h = np.maximum(p, 0)
        q = h @ W9.T + b9
        q0 = q - h[10] * W9[:, 10]
        parts.append(f"k{k:+d}: {P[k][j]:6.2f} {SH[q0.argmax()]}->{SH[q.argmax()]}")
    print(f"c{c} ep{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:4d} {st:4s} feet{d['mario_row_bottom'][i]:3d} "
          f"cam {d['camera_x'][i]} sx {d['mario_screen_x'][i]:3d} prevA {d['a_held_prev'][i]:2d} took "
          f"{SH[d['action'][i]]}{'*' if d['random'][i] else ''} | " + " | ".join(parts))
    if len(imgs) < 12:
        o = obs_for(d["tr"], d["rows"][i:i + 1])
        imgs += [o[0, 3], shift_cols(o, 2, keep_rows=12)[0, 3], shift_cols(o, 3, keep_rows=12)[0, 3]]
if imgs:
    write_png(HERE / "img" / "u10_p4_examples.png", montage(imgs, cols=3, scale=3))
