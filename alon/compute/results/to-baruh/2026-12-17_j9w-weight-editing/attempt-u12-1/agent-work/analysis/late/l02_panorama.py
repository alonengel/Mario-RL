"""Static level panorama beyond x ~850 from the pictures of calls 0 and 1, rendered with level-x ticks.
Writes img/pano_XXXX.png strips (2 screen px per level px horizontally, 6 image rows per picture row) and
img/pano_all.png (1:1 horizontally, 3 rows per picture row). Tick marks: every 16 px (block grid) short, every
64 px long with the level x printed.
Usage: python work/analysis/late/l02_panorama.py [--rebuild]"""
import sys
import numpy as np
from latelib import late_panorama, write_png, draw_text, HERE, R0

p = late_panorama(rebuild="--rebuild" in sys.argv)
g = p.g  # (72, L+2): rows R0..83, columns = level x (screen px)
L = g.shape[1]
x0 = 850
x1 = min(L - 2, 2400)
print("panorama columns", L, "rendering", x0, x1)


def render(xa, xb, hx, vy, name):
    sub = g[:, xa:xb]
    img = np.repeat(np.repeat(sub, vy, axis=0), hx, axis=1)
    img = np.clip(img, 0, 255).astype(np.uint8)
    top = np.zeros((14, img.shape[1]), np.uint8)
    for x in range(xa - xa % 16, xb, 16):
        c = (x - xa) * hx
        if c < 0:
            continue
        if x % 64 == 0:
            top[8:14, c:c + 1] = 255
            draw_text(top, 1, c + 1, str(x), 255, 1)
        else:
            top[11:14, c:c + 1] = 180
    # row ticks on the left side every 5 picture rows
    out = np.concatenate([top, img], 0)
    for r in range(0, 72, 5):
        rr = 14 + r * vy
        out[rr:rr + 1, 0:4] = 255
    write_png(HERE / "img" / name, out)


for xa in range(x0, x1, 400):
    render(xa, min(xa + 420, x1), 2, 6, f"pano_{xa:04d}.png")
render(x0, x1, 1, 3, "pano_all.png")
