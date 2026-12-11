# render last N pictures of an episode as a grid, annotated with x, action, dq
import numpy as np, sys
from PIL import Image, ImageDraw
call, e, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
start = int(sys.argv[4]) if len(sys.argv) > 4 else None
out = sys.argv[5] if len(sys.argv) > 5 else f"work/strip_{call}_{e}.png"
t = np.load(f"log/calls/{call}/trace.npz")
ep = t["episode"]; idx = np.flatnonzero(ep == e)
if start is None:
    idx = idx[-n:]
else:
    idx = idx[(t["step"][idx] >= start)][:n]
pics = t["picture"][idx]; x = t["x_before"][idx]; a = t["action"][idx]; r = t["random"][idx]
q = t["q"][idx]; dq = q[:, 1] - q[:, 0]; st = t["step"][idx]
S = 3  # scale
cols = 8
rows = (len(idx) + cols - 1) // cols
W, H = 84 * S, 84 * S + 14
img = Image.new("RGB", (cols * W, rows * H), (255, 255, 255))
d = ImageDraw.Draw(img)
for k in range(len(idx)):
    p = Image.fromarray(pics[k]).resize((84 * S, 84 * S), Image.NEAREST).convert("RGB")
    cx, cy = (k % cols) * W, (k // cols) * H
    img.paste(p, (cx, cy + 14))
    d.text((cx + 2, cy + 1), f"s{st[k]} x{x[k]} {'R' if r[k] else ''}a{a[k]} {dq[k]:+.2f}", fill=(0, 0, 0))
img.save(out)
print(out, img.size)
