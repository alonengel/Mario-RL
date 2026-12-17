"""Figure: for each active channel (rows) and each probe height (cols), the 7x7 map of mean(F(DOWN) - F(UP)) / p95real
(red = DOWN larger, blue = UP larger, full colour at |0.3|), with Mario's newest body cell marked (green corner ticks on
the cell whose centre is nearest his body centre, grid col 3). A second panel shows the Mario effect
mean(F(STATIC) - F(NONE)) / p95real. -> probe_maps.png; also prints per channel the column-3 profile at each height."""
import sys

import numpy as np

from auclib import OUT, ROOT, load0
from font import draw_text

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import save_png, upscale  # noqa: E402

ALIVE = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
YS = [30, 36, 42, 48, 54, 60, 66]
d, t = load0()
p95 = np.percentile(d["feat"][(d["m"] >= 100) & (d["m"] <= 125)], 95, axis=0) + 1e-3
z = np.load(OUT / "probe.npz")
meta = z["meta"]
D, U, S, N = z["DOWN"], z["UP"], z["STATIC"], z["NONE"]


def tile(v, vmax=0.3, k=9):
    v = np.clip(v / vmax, -1, 1)
    rgb = np.zeros(v.shape + (3,))
    rgb[..., 0] = 255 * (1 - np.clip(-v, 0, 1))
    rgb[..., 1] = 255 * (1 - np.abs(v))
    rgb[..., 2] = 255 * (1 - np.clip(v, 0, 1))
    return upscale(rgb.astype(np.uint8), k)


K = 9
T = 7 * K
gap = 4
panels = []
for title, A, B in (("MEAN F(DOWN)-F(UP) / P95", D, U), ("MARIO EFFECT F(STATIC)-F(NONE) / P95", S, N)):
    W = 40 + len(YS) * (T + gap)
    H = 30 + len(ALIVE) * (T + gap)
    img = np.full((H, W, 3), 30, np.uint8)
    draw_text(img, title, 2, 2, k=2)
    for j, yy in enumerate(YS):
        draw_text(img, f"Y{yy}", 16, 40 + j * (T + gap) + 18, k=2)
    for i, c in enumerate(ALIVE):
        draw_text(img, f"{c}", 30 + i * (T + gap) + 25, 4, k=2)
        for j, yy in enumerate(YS):
            s = meta[:, 1] == yy
            v = ((A[s] - B[s]).mean(0) / p95).reshape(64, 7, 7)[c]
            ti = tile(v)
            rM = int(np.clip(np.rint((yy - 2.5 - 17.5) / 8), 0, 6))
            y0, x0 = rM * K, 3 * K
            ti[y0, x0:x0 + 3] = (0, 160, 0)
            ti[y0:y0 + 3, x0] = (0, 160, 0)
            ti[y0 + K - 1, x0 + K - 3:x0 + K] = (0, 160, 0)
            ti[y0 + K - 3:y0 + K, x0 + K - 1] = (0, 160, 0)
            Y0, X0 = 30 + i * (T + gap), 40 + j * (T + gap)
            img[Y0:Y0 + T, X0:X0 + T] = ti
    panels.append(img)
sep = np.full((panels[0].shape[0], 16, 3), 0, np.uint8)
save_png(OUT / "probe_maps.png", np.concatenate([panels[0], sep, panels[1]], axis=1))
print("saved probe_maps.png")
# text: column-3 and column-2 profiles of D-U per channel at each height
for c in ALIVE:
    s_ = []
    for yy in YS:
        s = meta[:, 1] == yy
        v = ((D[s] - U[s]).mean(0) / p95).reshape(64, 7, 7)[c][:, 2:4].mean(1)
        s_.append("".join("+" if a > 0.05 else ("-" if a < -0.05 else ".") for a in v))
    print(f" ch {c:2d} col2-3 D-U sign by row (r0..r6) per height {YS}: " + " ".join(s_))
