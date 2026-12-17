"""Extract Mario's jump-pose sprite (deviation from the static panorama background) from real newest pictures where
he is in open sky near the scroll column. Saves sprite.npz (median-aligned template, feet at the last row) and
sprite_examples.png (real patches, upscaled). Background helper bg_frame() is reused by s8."""
import sys

import numpy as np

from auclib import OUT, ROOT, load0
from font import draw_text

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import save_png, upscale  # noqa: E402

PX = 256 / 84.0
PANO = np.load(ROOT / "work/analysis/jump-phase/pano_med.npy")


def bg_frame(S, hud=None):
    """84x84 background picture at absolute scroll S from the panorama (rows < 12 from `hud` or sky)."""
    c = np.arange(84)
    X = np.clip(np.rint(S + (c + 0.5) * PX - 0.5).astype(int), 0, PANO.shape[1] - 1)
    b = PANO[:, X].copy()
    if hud is not None:
        b[:12] = hud[:12]
    b = np.where(np.isnan(b), 137.0, b)
    return b


if __name__ == "__main__":
    d, t = load0()
    loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
    S_all = loc["S"]
    cand = np.flatnonzero((d["m"] >= 112) & (d["m"] <= 118) & (d["phase"] >= 1) & (d["phase"] <= 2) &
                          (d["y"] >= 28) & (d["y"] <= 44))
    rng = np.random.default_rng(3)
    pick = rng.choice(cand, 40, replace=False)
    patches, devs = [], []
    for j in pick:
        r = d["rows"][j]
        pic = t["picture"][r].astype(np.float32)
        bg = bg_frame(S_all[r], pic)
        dev = pic - bg
        y = int(d["y"][j])
        c0 = int(np.floor(d["m"][j] / PX)) - 2
        pt = dev[y - 8:y + 2, c0:c0 + 10]
        if np.abs(dev[y - 12:y - 8, c0:c0 + 10]).max() > 25 or np.abs(dev[y + 2:y + 5, c0:c0 + 10]).max() > 25:
            continue  # something else nearby
        patches.append(pic[y - 8:y + 2, c0:c0 + 10])
        devs.append(pt)
    devs = np.array(devs)
    print("clean patches:", len(devs))
    # align by the column of maximal |dev| mass and the feet row (last significant row)
    al = []
    for pt in devs:
        a = np.abs(pt)
        rows_sig = np.flatnonzero(a.max(1) > 20)
        cols_sig = np.flatnonzero(a.max(0) > 20)
        if len(rows_sig) == 0 or len(cols_sig) == 0:
            continue
        r1 = rows_sig.max()
        cc = int(round((a.sum(0) * np.arange(10)).sum() / a.sum()))
        q = np.zeros((9, 7))
        for i in range(9):
            for k in range(7):
                rr, kk = r1 - 8 + i, cc - 3 + k
                if 0 <= rr < pt.shape[0] and 0 <= kk < 10:
                    q[i, k] = pt[rr, kk]
        al.append(q)
    al = np.array(al)
    tmpl = np.median(al, axis=0)
    print("aligned", len(al), "template (dev from background, feet = last row):")
    print(np.round(tmpl).astype(int))
    np.savez(OUT / "sprite.npz", tmpl=tmpl, aligned=al)
    tiles = [upscale(np.clip(p, 0, 255).astype(np.uint8), 8) for p in patches[:16]]
    tiles.append(upscale(np.clip(137 + np.pad(tmpl, ((1, 0), (1, 2))), 0, 255).astype(np.uint8), 8))
    H, W = tiles[0].shape
    canvas = np.full((2 * (H + 4) + 20, 9 * (W + 4), 3), 40, np.uint8)
    for i, ti in enumerate(tiles):
        r, c = divmod(i, 9)
        hh, ww = ti.shape
        canvas[20 + r * (H + 4): 20 + r * (H + 4) + hh, c * (W + 4): c * (W + 4) + ww] = ti[..., None]
    draw_text(canvas, "REAL MARIO PATCHES (NEWEST PICTURE) + TEMPLATE (LAST)", 2, 2, k=2)
    save_png(OUT / "sprite_examples.png", canvas)
