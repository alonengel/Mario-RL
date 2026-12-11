# render selected decisions (by step) of an episode at high zoom
import numpy as np, sys
from PIL import Image, ImageDraw
call, e = sys.argv[1], int(sys.argv[2])
steps = [int(s) for s in sys.argv[3].split(",")]
out = sys.argv[4]
S = int(sys.argv[5]) if len(sys.argv) > 5 else 5
t = np.load(f"log/calls/{call}/trace.npz")
ep = t["episode"]; idx = np.flatnonzero(ep == e)
sel = [i for i in idx if t["step"][i] in steps]
cols = min(4, len(sel)); rows = (len(sel) + cols - 1) // cols
W, H = 84 * S, 84 * S + 16
img = Image.new("RGB", (cols * W, rows * H), (255, 255, 255)); d = ImageDraw.Draw(img)
for k, i in enumerate(sel):
    p = Image.fromarray(t["picture"][i]).resize((84 * S, 84 * S), Image.NEAREST).convert("RGB")
    dd = ImageDraw.Draw(p)
    for g in range(0, 84, 8):  # grid every 8 picture px
        dd.line([(g * S, 0), (g * S, 84 * S)], fill=(255, 0, 0) if g % 16 == 0 else (255, 180, 180))
        dd.line([(0, g * S), (84 * S, g * S)], fill=(255, 0, 0) if g % 16 == 0 else (255, 180, 180))
    cx, cy = (k % cols) * W, (k // cols) * H
    img.paste(p, (cx, cy + 16))
    q = t["q"][i]
    d.text((cx + 2, cy + 2), f"s{t['step'][i]} x{t['x_before'][i]} {'R' if t['random'][i] else ''}a{t['action'][i]} dq{q[1]-q[0]:+.2f}", fill=(0, 0, 0))
img.save(out); print(out, img.size)
