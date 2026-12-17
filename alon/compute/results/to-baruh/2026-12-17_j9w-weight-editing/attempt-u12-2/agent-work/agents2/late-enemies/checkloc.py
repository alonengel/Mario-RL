"""Render a random sample of frames with locator marks to check false positives.
python checkloc.py CALL XMIN XMAX N SEED NAME"""
import sys

import numpy as np

from common import ROOT, trace

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png  # noqa: E402

call, x0, x1, n, seed, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
t = trace(call)
L = np.load(ROOT / "work" / "agents2" / "late-enemies" / f"loc_{call}.npz")
x = t["x_before"]
cand = np.flatnonzero((x >= x0) & (x <= x1))
rng = np.random.default_rng(seed)
sel = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
imgs = []
for i in sel:
    g = t["picture"][i]
    rgb = np.stack([g, g, g], -1).astype(np.uint8).copy()
    c0, c1 = int(np.floor(L["mc"][i, 0])), int(np.ceil(L["mc"][i, 1]))
    c0, c1 = max(0, c0), min(83, c1)
    top, bot = L["mr"][i]
    if top >= 0 and c1 > c0:
        rgb[top:bot + 1, c0] = (0, 255, 0)
        rgb[top:bot + 1, c1] = (0, 255, 0)
    for k in range(L["ng"][i] if L["ng"][i] <= 4 else 4):
        g0, g1 = L["g"][i, k]
        rgb[73:75, max(0, g0):min(84, g1 + 1)] = (255, 0, 0)
    imgs.append(rgb[30:80])
    print(f"ep {t['episode'][i]} step {t['step'][i]} x {x[i]} goombas {L['g'][i, :L['ng'][i]].tolist()} mario {L['mc'][i].round(1).tolist()} {L['mr'][i].tolist()}")
write_png(ROOT / "work" / "img" / f"late-enemies_{name}.png", tile(imgs, 4, pad=2, value=60), scale=3)
