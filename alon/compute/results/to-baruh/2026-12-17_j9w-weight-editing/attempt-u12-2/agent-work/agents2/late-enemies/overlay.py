"""Overlay locator output on frames: python overlay.py CALL EP FROM TO [--ncol N] [--scale S] [--out NAME]
Green box = Mario (predicted columns, detected rows), red bar = goomba box (rows 73-74). Prints numeric results."""
import argparse
import sys

import numpy as np

from common import NAMES, ROOT, rows_of, trace
from locate import locate_episode, summary

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("ep", type=int)
p.add_argument("start", type=int)
p.add_argument("end", type=int)
p.add_argument("--ncol", type=int, default=4)
p.add_argument("--scale", type=int, default=4)
p.add_argument("--rows", default="30:80")
p.add_argument("--out", default="")
a = p.parse_args()
t = trace(a.call)
allrows = rows_of(t, a.ep)
loc = locate_episode(t, allrows)
r0, r1 = (int(v) for v in a.rows.split(":"))
imgs = []
for L in loc:
    i = L["i"]
    st = t["step"][i]
    if st < a.start or st > a.end:
        continue
    g = t["picture"][i]
    rgb = np.stack([g, g, g], -1).astype(np.uint8).copy()
    c0, c1 = int(np.floor(L["mc"][0])), int(np.ceil(L["mc"][1]))
    c0, c1 = max(0, c0), min(83, c1)
    if L["mr"] is not None and c1 > c0:
        top, bot, nn = L["mr"]
        rgb[top:bot + 1, c0] = (0, 255, 0)
        rgb[top:bot + 1, c1] = (0, 255, 0)
        rgb[max(0, top - 1), c0:c1 + 1] = (0, 255, 0)
        rgb[min(83, bot + 1), c0:c1 + 1] = (0, 255, 0)
    for (g0, g1) in L["g"]:
        rgb[73:75, max(0, g0):min(84, g1 + 1)] = (255, 0, 0)
    imgs.append(rgb[r0:r1])
    gap, feet = summary(L)
    gs = " ".join(f"[{g0}-{g1}]" for g0, g1 in L["g"])
    print(f"step {st} x {t['x_before'][i]} {NAMES[t['action'][i]]:6s}{'*' if t['random'][i] else ' '} cam {L['cam']:.0f}({L['src']}) "
          f"mario cols {L['mc'][0]:.1f}-{L['mc'][1]:.1f} rows {L['mr']} | goombas {gs} | gap {gap:.0f} feet {feet:.0f}")
name = a.out or f"ov_c{a.call}e{a.ep}_{a.start}-{a.end}"
out = ROOT / "work" / "img" / f"late-enemies_{name}.png"
write_png(out, tile(imgs, a.ncol, pad=2, value=60), scale=a.scale)
print("wrote", out)
