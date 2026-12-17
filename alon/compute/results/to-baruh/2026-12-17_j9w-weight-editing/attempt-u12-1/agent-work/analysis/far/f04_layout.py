"""Exact extents of the static level objects from the far panorama (pano_far.npz, f03_panorama.py).
For each band of picture rows, print the runs of level x where the band differs from the sky (|g - 137| > 20 in at
least 2 rows of the band), and the same runs snapped to the 16-px block grid. Bands:
  high blocks  rows 28-33 (top surface y 80)
  mid blocks   rows 51-56 (top surface y 144)
  hill/bush    rows 60-71 (background objects: hills, bushes; and pipes/stairs if any)
  ground       rows 74-83 (a pit = sky here)
Also writes a 2x zoom of the panorama for X0..X1 with labelled ticks.
Usage: python work/analysis/far/f04_layout.py [X0 X1]
"""
import sys
import numpy as np
from farlib import write_png, draw_text, HERE

d = dict(np.load(HERE / "pano_far.npz"))
g = d["g"]            # rows 12..83
cover = d["cover"]
R0 = 12
X0 = int(sys.argv[1]) if len(sys.argv) > 1 else 1424
X1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
bands = {"high blocks 28-33": (28, 34), "mid blocks 51-56": (51, 57), "rows 34-50": (34, 51),
         "hill/bush 60-71": (60, 72), "ground 74-83": (74, 84)}
for name, (r0, r1) in bands.items():
    sub = g[r0 - R0:r1 - R0, X0:X1]
    diff = (np.abs(sub - 137) > 20).sum(0) >= 2
    if name.startswith("ground"):
        diff = ~((np.abs(sub - 137) <= 6).all(0))   # ground present unless the whole band is sky
    runs, j = [], 0
    while j < len(diff):
        if diff[j]:
            k = j
            while k + 1 < len(diff) and diff[k + 1]:
                k += 1
            runs.append((X0 + j, X0 + k))
            j = k + 1
        else:
            j += 1
    txt = []
    for a, b in runs:
        if b - a < 3:
            continue
        sa, sb = int(round(a / 16) * 16), int(round((b + 1) / 16) * 16) - 1
        cov = cover[a:b + 1].min()
        txt.append(f"{a}-{b} (grid {sa}-{sb}, cov {cov:.0f})")
    print(f"{name}: " + "; ".join(txt))

# zoomed render
x0, x1 = X0, X1
img = np.nan_to_num(g[:, x0:x1], nan=0).clip(0, 255).astype(np.uint8)
img = np.repeat(np.repeat(img, 6, axis=0), 2, axis=1)
H, W = img.shape
out = np.full((H + 18, W), 30, np.uint8)
out[:H] = img
for x in range(x0 + (-x0) % 16, x1, 16):
    out[H:H + 3, (x - x0) * 2] = 255
    if x % 64 == 0:
        out[H:H + 7, (x - x0) * 2] = 255
        draw_text(out, H + 9, max(0, (x - x0) * 2 - 8), str(x), 255, 1)
# row ticks on the left every 8 picture rows
for r in range(16, 84, 8):
    out[(r - R0) * 6, 0:6] = 255
write_png(HERE / "img" / f"panoz_{x0}_{x1}.png", out)
print("wrote", f"panoz_{x0}_{x1}.png")
