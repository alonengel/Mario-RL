"""Picture sheets for the report (all 4 frames of each observation, oldest left; scale 3):
  img/g1_landings.png   rows: c2 ep11 s35 (pre139 14.00, unit 10 fires), c2 ep16 s46 (13.30, fires),
                        c3 ep12 s44 (9.37, does not fire, died), c3 ep28 s28 (8.78, does not fire, died)
  img/u2_x1844.png      c2 ep24 s358 (unit 2 fires at x 1844, pre37 20.79) and the pit-2 edge row c2 ep26 s217 (22.15)
  img/hud_examples.png  the top 14 rows of the newest frame for 6 random observations (HUD digits differ)
Usage: python work/analysis/critic/c29_pictures.py"""
import numpy as np

from crlib import HERE, load, obs_for, write_png, montage

D = {c: load(c, with_state=False) for c in (2, 3)}


def stack(c, ep, st):
    d = D[c]
    i = int(np.flatnonzero((d["episode"] == ep) & (d["step"] == st))[0])
    return list(obs_for(d["tr"], d["rows"][i:i + 1])[0])


imgs = []
for c, ep, st in ((2, 11, 35), (2, 16, 46), (3, 12, 44), (3, 28, 28)):
    imgs += stack(c, ep, st)
write_png(HERE / "img" / "g1_landings.png", montage(imgs, cols=4, scale=3))
imgs = stack(2, 24, 358) + stack(2, 26, 217)
write_png(HERE / "img" / "u2_x1844.png", montage(imgs, cols=4, scale=3))
rng = np.random.default_rng(1)
d = D[2]
sel = rng.choice(len(d["rows"]), 6, replace=False)
tops = [d["tr"]["picture"][d["rows"][i]][:14] for i in sel]
write_png(HERE / "img" / "hud_examples.png", montage(tops, cols=1, scale=4))
print("written")
