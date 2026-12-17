"""Static panorama of the far level from the pictures of calls 0-4 with camera >= CAM_MIN (default 1300), using the
state-table cameras and the two-pass outlier-rejecting Panorama of work/analysis/state/camlib.py (Mario's own level-x
window is never accumulated). Output:
  far/pano_far.npz                      (generic g: rows 12..83 x level x 0..L, plus sample counts)
  far/img/pano_far_X0_X1.png            (1 screen px per level px horizontally, 3 px per picture row vertically,
                                         ticks every 16 px, labels every 64 px)
Also prints, per level x column band, the number of pictures that cover it.
Usage: python work/analysis/far/f03_panorama.py [CAM_MIN]
"""
import sys
import numpy as np
from farlib import load, write_png, draw_text, HERE, ROOT

sys.path.insert(0, str(ROOT / "work" / "analysis" / "state"))
from camlib import Panorama, prev_index, R0  # noqa: E402

CAM_MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 1300
pics, cams, lo, hi = [], [], [], []
for call in range(5):
    res, tr, z = load(call)
    cam = z["camera_x"].astype(np.int64)
    xb = tr["x_before"].astype(np.int64)
    prev = prev_index(tr["episode"], tr["step"])
    xp = np.where(prev >= 0, xb[np.maximum(prev, 0)], xb)
    m = np.flatnonzero(cam >= CAM_MIN)
    pics.append(tr["picture"][m])
    cams.append(cam[m])
    lo.append(np.minimum(xb, xp)[m] - 10)
    hi.append(np.maximum(xb, xp)[m] + 26)
    print(f"call {call}: {len(m)} pictures with camera >= {CAM_MIN}")
pic = np.concatenate(pics)
cam = np.concatenate(cams)
excl = (np.concatenate(lo), np.concatenate(hi))
L = int(cam.max() + 300)
p = Panorama(L).build(pic, cam, excl, np.arange(len(cam)))
cover = np.zeros(L + 2)
for c in cam:
    cover[c:c + 256] += 1
np.savez_compressed(HERE / "pano_far.npz", g=p.g, g_unst=p.g_unst, cover=cover, cam_min=CAM_MIN)
for x0 in range(CAM_MIN, L - 200, 64):
    print(f"x {x0:5d}-{x0 + 63:5d}: pictures covering {cover[x0:x0 + 64].min():.0f}-{cover[x0:x0 + 64].max():.0f}")


def render(x0, x1, name):
    g = p.g[:, x0:x1]
    g = np.nan_to_num(g, nan=0).clip(0, 255).astype(np.uint8)
    img = np.repeat(g, 3, axis=0)
    H, W = img.shape
    out = np.full((H + 16, W), 30, np.uint8)
    out[:H] = img
    for x in range(x0 - x0 % 16 + 16 if x0 % 16 else x0, x1, 16):
        out[H:H + 3, x - x0] = 255
        if x % 64 == 0:
            out[H:H + 6, x - x0] = 255
            draw_text(out, H + 7, max(0, x - x0 - 6), str(x), 255, 1)
    write_png(HERE / "img" / f"{name}.png", out)
    print("wrote", name)


for x0 in range(CAM_MIN, L - 100, 400):
    render(x0, min(x0 + 448, L), f"pano_far_{x0}_{min(x0 + 448, L)}")
