"""Column tuning curves of selected features for pipes (2/3/4 tiles), goomba, pit, Mario (synthetic, static stacks)."""
import numpy as np
from probe_lib import make_bg, SPR, pit, feats, static
from common import ME

np.set_printoptions(precision=1, suppress=True, linewidth=250)
bg = make_bg()


def paste_crop(img, name, r, c, max_row=71):
    p, m = SPR[name]
    out = img.copy()
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            rr, cc = r + i, c + j
            if 0 <= rr <= max_row and 0 <= cc < 84 and m[i, j]:
                out[rr, cc] = p[i, j]
    return out


cols = list(range(0, 78, 2))
F0 = feats(static(bg)[None])[0].reshape(-1)
sets = {
    "pipe4": [static(paste_crop(bg, "pipe4", 50, c)) for c in cols],
    "pipe3": [static(paste_crop(bg, "pipe4", 56, c)) for c in cols],
    "pipe2": [static(paste_crop(bg, "pipe4", 61, c)) for c in cols],
    "goomba": [static(paste_crop(bg, "goomba", 67, c, 72)) for c in cols],
    "mario": [static(paste_crop(bg, "mario_jump", 66, c, 72)) for c in cols],
    "pit": [static(pit(bg, c)) for c in cols],
}
R = {k: feats(np.stack(v)).reshape(len(cols), -1) for k, v in sets.items()}
np.savez(ME / "tuning.npz", cols=np.array(cols), F0=F0, **R)
cand = [2538, 2539, 2537, 2390, 2391, 2389, 233, 234, 235, 331, 332, 1899, 1900, 1901, 1893, 1894, 228, 227, 2775, 2776,
        1214, 1215, 1207, 1200, 1201, 3117, 3118, 136, 137, 2781, 2782, 2783]
print("cols:", cols)
for f in cand:
    c, r, col = f // 49, (f % 49) // 7, f % 7
    print(f"\nf{f} ch{c} r{r} c{col} (bg {F0[f]:.1f})")
    for k in R:
        print(f"  {k:7s}" + "".join(f"{v:5.1f}" for v in R[k][:, f]))
