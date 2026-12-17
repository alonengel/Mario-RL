"""Validation montages: crops around Mario with the locator's box drawn (red = box rows top..feet over band cols;
green tick = evidence-weighted column). Each tile also carries a small strip on top encoding nothing; the legend is
printed (tile index, episode, pos, x, feet row, conf).
python viz.py NAME.png MODE [N] [SEED]
MODE: random | lowconf | list:EP:POS,EP:POS,...  | ep:EP:FROM:TO
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace, stack_index  # noqa: E402
from png import montage, save_png, upscale  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
ep = t["episode"]
_, _, pos = stack_index(t)
name, mode = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 20
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rng = np.random.default_rng(seed)
if mode == "random":
    sel = np.sort(rng.choice(len(ep), N, replace=False))
elif mode == "strat":
    # non-timeout episodes, stratified over feet row bins
    stuck = np.isin(ep, [3, 4, 15, 24, 28])
    yb = L["y_dp"]
    bins = [(17, 40), (41, 50), (51, 55), (56, 56), (57, 66), (67, 71), (72, 72), (73, 86)]
    sel = []
    for a, b in bins:
        cand = np.flatnonzero(~stuck & (yb >= a) & (yb <= b))
        k = min(len(cand), max(1, N // len(bins)))
        if k:
            sel += list(rng.choice(cand, k, replace=False))
    sel = np.sort(np.array(sel))
elif mode == "lowconf":
    o = np.argsort(L["conf"])
    sel = np.sort(o[:N])
elif mode.startswith("list:"):
    sel = []
    for item in mode[5:].split(","):
        e, p = map(int, item.split(":"))
        sel.append(np.flatnonzero(ep == e)[p])
    sel = np.array(sel)
elif mode.startswith("ep:"):
    _, e, a, b = mode.split(":")
    rr = np.flatnonzero(ep == int(e))
    sel = rr[int(a):int(b)]
else:
    raise SystemExit("bad mode")
CR = 22  # crop half size
tiles = []
for k, i in enumerate(sel):
    pic = t["picture"][i]
    rgb = np.stack([pic] * 3, -1).astype(np.uint8)
    pad = np.full((84 + 2 * CR, 84 + 2 * CR, 3), 60, np.uint8)
    pad[CR:CR + 84, CR:CR + 84] = rgb
    yb, yt = int(round(L["y"][i])), int(round(L["top"][i]))
    lo, hi = int(L["band_lo"][i]), int(L["band_hi"][i])
    # box outline (one pixel outside the box)
    r0, r1, c0, c1 = yt - 1 + CR, min(yb + 1, 87) + CR, lo - 1 + CR, hi + 1 + CR
    pad[r0, c0:c1 + 1] = (255, 0, 0)
    pad[r1, c0:c1 + 1] = (255, 0, 0)
    pad[r0:r1 + 1, c0] = (255, 0, 0)
    pad[r0:r1 + 1, c1] = (255, 0, 0)
    if not np.isnan(L["colc"][i]):
        cc = int(round(L["colc"][i])) + CR
        pad[r1 + 2:r1 + 4, cc] = (0, 255, 0)
    cy = int(np.clip((yb + yt) // 2, 0, 83)) + CR
    cx = (lo + hi) // 2 + CR
    crop = pad[cy - CR:cy + CR, cx - CR:cx + CR]
    tiles.append(upscale(crop, 4))
    print(f"[{k:2d}] ep {ep[i]:2d} pos {pos[i]:4d} x {t['x_before'][i]:4d} act {NAMES[t['action'][i]]:6s} "
          f"feet {L['y'][i]:4.0f} top {L['top'][i]:4.0f} conf {L['conf'][i]:5.1f} m {L['m'][i]}")
save_png(OUT / name, montage(tiles, cols=5, pad=4, fill=255))
print("saved", OUT / name)
