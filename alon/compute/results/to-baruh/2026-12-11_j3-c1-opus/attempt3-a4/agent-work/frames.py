"""Save a grid of recorded pictures (upscaled) for one episode and a range of decisions, labelled with x, action, dQ."""
import sys
import numpy as np
from PIL import Image, ImageDraw
call, epi, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
out = sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 8
t = np.load(f"<packet>/log/calls/{call}/trace.npz")
m = np.flatnonzero(t["episode"] == epi)
sel = [i for i in m if s0 <= t["step"][i] <= s1]
S = 4
tiles = []
for i in sel:
    im = Image.fromarray(t["picture"][i]).resize((84 * S, 84 * S), Image.NEAREST).convert("RGB")
    d = ImageDraw.Draw(im)
    # grid every 7 picture pixels (one conv-3 cell is about 12 px but this helps reading positions)
    for g in range(0, 84, 12):
        d.line([(g * S, 0), (g * S, 84 * S)], fill=(60, 60, 200))
        d.line([(0, g * S), (84 * S, g * S)], fill=(60, 60, 200))
    dq = t["q"][i, 1] - t["q"][i, 0]
    d.rectangle([0, 0, 84 * S, 14], fill=(0, 0, 0))
    d.text((2, 1), f"s{t['step'][i]} x{t['x_before'][i]} a{t['action'][i]}{'R' if t['random'][i] else ''} dQ{dq:+.2f}", fill=(255, 255, 0))
    tiles.append(im)
rows = (len(tiles) + cols - 1) // cols
G = Image.new("RGB", (cols * 84 * S, rows * 84 * S), (128, 128, 128))
for k, im in enumerate(tiles):
    G.paste(im, ((k % cols) * 84 * S, (k // cols) * 84 * S))
G.save(out)
print("saved", out, len(tiles))
