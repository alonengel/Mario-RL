"""Render chosen decisions of a call large. usage: frames.py CALL EP FIRST_ROW_OFFSET_FROM_END COUNT [cols] [scale]"""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parent.parent
call, e, back, count = (int(a) for a in sys.argv[1:5])
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 4
scale = int(sys.argv[6]) if len(sys.argv) > 6 else 5
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
idx = np.flatnonzero(t["episode"] == e)
sel = idx[len(idx) - back: len(idx) - back + count]
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
W, H = 84 * scale, 84 * scale + 16
rows = (len(sel) + cols - 1) // cols
canvas = Image.new("RGB", (cols * W, rows * H), (0, 0, 0))
dr = ImageDraw.Draw(canvas)
for k, i in enumerate(sel):
    im = Image.fromarray(t["picture"][i]).resize((84 * scale, 84 * scale), Image.NEAREST).convert("RGB")
    d2 = ImageDraw.Draw(im)
    for g in range(0, 84, 7):  # grid lines every 7 pixels (= feature cell size approx)
        d2.line([(g * scale, 0), (g * scale, 84 * scale)], fill=(60, 60, 200))
        d2.line([(0, g * scale), (84 * scale, g * scale)], fill=(60, 60, 200))
    cx, cy = (k % cols) * W, (k // cols) * H
    canvas.paste(im, (cx, cy + 16))
    dr.text((cx + 3, cy + 2), f"row{i} step{t['step'][i]} x{t['x_before'][i]} a={t['action'][i]}{'*' if t['random'][i] else ''} dq={dq[i]:+.2f}", fill=(255, 255, 0))
out = ROOT / "work" / f"f_{call:03d}_ep{e:02d}_{back}_{count}.png"
canvas.save(out)
print(out)
