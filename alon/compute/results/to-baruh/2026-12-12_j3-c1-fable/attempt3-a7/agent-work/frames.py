import sys
import numpy as np
from PIL import Image, ImageDraw
call = int(sys.argv[1]); e = int(sys.argv[2]); n = int(sys.argv[3]); out = sys.argv[4]
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
endoff = int(sys.argv[6]) if len(sys.argv) > 6 else 0
t = np.load(f"log/calls/{call:03d}/trace.npz")
idx = np.where(t["episode"] == e)[0]
if endoff: idx = idx[:-endoff]
idx = idx[::-1][::stride][:n][::-1]
k = 3; ncol = 8
nrow = (len(idx) + ncol - 1) // ncol
W, H = 84 * k, 84 * k + 12
im = Image.new("L", (ncol * (W + 2), nrow * (H + 2)), 90)
d = ImageDraw.Draw(im)
for j, i in enumerate(idx):
    r, c = divmod(j, ncol)
    p = Image.fromarray(t["picture"][i]).resize((W, 84 * k), Image.NEAREST)
    im.paste(p, (c * (W + 2), r * (H + 2) + 12))
    q = t["q"][i]
    d.text((c * (W + 2) + 1, r * (H + 2)), f"s{t['step'][i]} x{t['x_before'][i]} d{q[1]-q[0]:+.2f} a{t['action'][i]}{'R' if t['random'][i] else ''}", fill=255)
im.save(out)
print(out, im.size)
