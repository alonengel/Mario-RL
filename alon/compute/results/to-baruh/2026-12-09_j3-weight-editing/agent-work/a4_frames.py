"""Contact sheet of the pictures of a trace.
usage: a4_frames.py CALL EPISODE [last N decisions | START:END step indices in the episode] [out.png]
Each tile: the 84x84 picture enlarged x3, with x, action (J/.), r if random, and Q1-Q0."""
import sys

import numpy as np
from PIL import Image, ImageDraw

call, epi = int(sys.argv[1]), int(sys.argv[2])
sel = sys.argv[3] if len(sys.argv) > 3 else "24"
out = sys.argv[4] if len(sys.argv) > 4 else f"work/frames_c{call}_e{epi}.png"
t = np.load(f"log/calls/{call:03d}/trace.npz")
m = np.flatnonzero(t["episode"] == epi)
if ":" in sel:
    a, b = (int(v) for v in sel.split(":"))  # step numbers as in the trace
    m = m[(t["step"][m] >= a) & (t["step"][m] < b)]
else:
    m = m[-int(sel):]
pics, x, q, act, rnd, st = t["picture"][m], t["x_before"][m], t["q"][m], t["action"][m], t["random"][m], t["step"][m]
S, cols = 3, 8
rows = (len(m) + cols - 1) // cols
tw, th = 84 * S + 4, 84 * S + 14
sheet = Image.new("L", (cols * tw, rows * th), 0)
dr = ImageDraw.Draw(sheet)
for i in range(len(m)):
    im = Image.fromarray(pics[i]).resize((84 * S, 84 * S), Image.NEAREST)
    ox, oy = (i % cols) * tw, (i // cols) * th
    sheet.paste(im, (ox, oy + 12))
    dr.text((ox + 1, oy), f"s{st[i]} x{x[i]} {'J' if act[i] else '.'}{'r' if rnd[i] else ''} {q[i, 1] - q[i, 0]:+.2f}", fill=255)
sheet.save(out)
print(out, sheet.size)
