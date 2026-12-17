"""Gray values of Mario vs other moving objects where the background is plain sky (137).
Mario pixels: inside the locator box of confident airborne frames (feet <= 62) where the box background is sky.
Other objects: evidence pixels outside Mario's band (cols at least 4 away) where the background is sky."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
PX = 256 / 84.0
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
med = np.load(OUT / "pano_med.npy")
pics = t["picture"]
n = len(pics)
c = np.arange(84)
mario_vals, other_vals = [], []
rng = np.random.default_rng(0)
for i in rng.choice(n, 4000, replace=False):
    S = L["S"][i]
    X = np.clip(np.rint(S + (c + 0.5) * PX - 0.5).astype(int), 0, med.shape[1] - 1)
    bg = med[:, X]
    pic = pics[i].astype(np.float32)
    sky = (bg == 137)
    lo, hi = L["band_lo"][i], L["band_hi"][i]
    yb, yt = int(L["y"][i]), int(L["top"][i])
    if L["conf"][i] > 8 and yb <= 62:
        box = np.zeros((84, 84), bool)
        box[yt:yb + 1, lo:hi + 1] = True
        win = box & sky
        # all pixels in the box over sky that differ from sky by > 6
        v = pic[win & (np.abs(pic - 137) > 6)]
        mario_vals.append(v)
    out = np.ones((84, 84), bool)
    out[:, max(0, lo - 4):hi + 5] = False
    out[:20] = False
    v = pic[out & sky & (np.abs(pic - 137) > 6)]
    other_vals.append(v)
mv = np.concatenate(mario_vals)
ov = np.concatenate(other_vals)
print("Mario-box pixels over sky (|d|>6): n", len(mv), "percentiles 0.1,1,5,50,95,99,99.9:",
      np.percentile(mv, [0.1, 1, 5, 50, 95, 99, 99.9]).round(0))
print("other moving pixels over sky: n", len(ov), "percentiles 0.1,1,5,50,95,99,99.9:",
      np.percentile(ov, [0.1, 1, 5, 50, 95, 99, 99.9]).round(0))
for lo_, hi_ in [(0, 80), (80, 88), (88, 95), (95, 176), (176, 185), (185, 256)]:
    print(f"value in [{lo_},{hi_}): Mario {np.mean((mv >= lo_) & (mv < hi_)):.4f}  other {np.mean((ov >= lo_) & (ov < hi_)):.4f}")
