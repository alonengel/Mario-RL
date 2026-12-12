"""contact sheet: python sheet.py CALL EP X_FROM X_TO OUT.png [last N] [cols] [scale]"""
import numpy as np, sys
from PIL import Image, ImageDraw
call, e, x0, x1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
last = int(sys.argv[6]) if len(sys.argv) > 6 else 0
cols = int(sys.argv[7]) if len(sys.argv) > 7 else 6
S = int(sys.argv[8]) if len(sys.argv) > 8 else 4
t = np.load(f"log/calls/{call}/trace.npz")
m = np.flatnonzero(t["episode"] == e)
x = t["x_before"][m]
sel = m[(x >= x0) & (x <= x1)]
if last: sel = m[-last:]
rows = (len(sel) + cols - 1) // cols
W, H = 84 * S + 2, 84 * S + 14
img = Image.new("L", (cols * W, rows * H), 0)
d = ImageDraw.Draw(img)
for i, idx in enumerate(sel):
    p = Image.fromarray(t["picture"][idx]).resize((84 * S, 84 * S), Image.NEAREST)
    r, c = divmod(i, cols)
    img.paste(p, (c * W, r * H + 14))
    q = t["q"][idx]
    d.text((c * W + 2, r * H + 1), f"s{t['step'][idx]} x{t['x_before'][idx]} dq{q[1]-q[0]:+.1f} a{t['action'][idx]}{'R' if t['random'][idx] else ''}", fill=255)
img.save(out)
print(out, len(sel), "frames", img.size)
