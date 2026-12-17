"""Render the newest pictures of decisions of one episode with a label under each tile:
step, x, action (* = random), feet row, a_pref.
Usage: python work/analysis/late/l04_frames.py CALL EP FROM TO NAME [COLS] [SCALE] [C0 C1]
(FROM/TO are steps, TO exclusive; C0..C1 = picture columns kept, default all)."""
import sys
import numpy as np
from latelib import load, write_png, draw_text, short, HERE

call, e, lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 6
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 3
c0 = int(sys.argv[8]) if len(sys.argv) > 8 else 0
c1 = int(sys.argv[9]) if len(sys.argv) > 9 else 84
res, tr, z = load(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
tiles = []
for i in m:
    im = tr["picture"][i][12:84, c0:c1]
    im = np.kron(im, np.ones((scale, scale), np.uint8))
    lab = np.zeros((14, im.shape[1]), np.uint8)
    a = tr["action"][i]
    txt = f"{tr['step'][i]} x{tr['x_before'][i]} {short(a)}{'*' if tr['random'][i] else ''}"
    draw_text(lab, 1, 1, txt.replace("x", " "), 255, 1)
    ft = z["mario_row_bottom"][i]
    txt2 = f"{ft} aP{z['a_pref'][i]:+.1f} q{tr['q'][i].max():.0f}"
    draw_text(lab, 8, 1, txt2.replace("aP", "a").replace("q", " q"), 200, 1)
    tiles.append(np.concatenate([im, lab], 0))
h, w = tiles[0].shape
rows = (len(tiles) + cols - 1) // cols
out = np.full((rows * (h + 2), cols * (w + 2)), 60, np.uint8)
for k, t in enumerate(tiles):
    r, c = divmod(k, cols)
    out[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = t
write_png(HERE / "img" / f"{name}.png", out)
for i in m:
    q = tr["q"][i]
    od = np.argsort(-q)
    print(f"step {tr['step'][i]:4d} x {tr['x_before'][i]:4d} {short(tr['action'][i]):4s}{'*' if tr['random'][i] else ' '} "
          f"ft {z['mario_row_bottom'][i]:3d} {'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))}"
          f"{'CJ' if z['can_jump'][i] else '  '} aP {z['a_pref'][i]:+6.2f} qmax {q.max():6.2f} "
          f"top {short(od[0])}={q[od[0]]:.2f} {short(od[1])}={q[od[1]]:.2f} {short(od[2])}={q[od[2]]:.2f}")
