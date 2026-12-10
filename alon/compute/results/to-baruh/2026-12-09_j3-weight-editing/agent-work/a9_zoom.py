"""Zoomed crops of recorded pictures. usage: a9_zoom.py CALL EP S0 S1 out.png [r0 r1 c0 c1] [scale] [cols]"""
import sys

import numpy as np
from PIL import Image, ImageDraw

call, epi, s0, s1 = (int(v) for v in sys.argv[1:5])
out = sys.argv[5]
r0, r1, c0, c1 = (int(v) for v in sys.argv[6:10]) if len(sys.argv) > 9 else (30, 84, 20, 84)
S = int(sys.argv[10]) if len(sys.argv) > 10 else 5
cols = int(sys.argv[11]) if len(sys.argv) > 11 else 6
t = np.load(f"log/calls/{call:03d}/trace.npz")
m = np.flatnonzero((t["episode"] == epi) & (t["step"] >= s0) & (t["step"] < s1))
h, wd = (r1 - r0) * S, (c1 - c0) * S
rows = (len(m) + cols - 1) // cols
sheet = Image.new("L", (cols * (wd + 4), rows * (h + 14)), 0)
dr = ImageDraw.Draw(sheet)
for k, i in enumerate(m):
    im = Image.fromarray(t["picture"][i][r0:r1, c0:c1]).resize((wd, h), Image.NEAREST)
    ox, oy = (k % cols) * (wd + 4), (k // cols) * (h + 14)
    sheet.paste(im, (ox, oy + 12))
    q = t["q"][i]
    dr.text((ox + 1, oy), f"s{t['step'][i]} x{t['x_before'][i]} {'J' if t['action'][i] else '.'}{'r' if t['random'][i] else ''} {q[1] - q[0]:+.2f}", fill=255)
sheet.save(out)
print(out, sheet.size)
