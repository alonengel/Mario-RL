"""Picture sheets (img/): each line = the 4 frames (oldest -> newest) of one observation, scaled x3.
  g1_f2_vs_lft.png   call 4: ep 8 s40 (last falling decision), s41 (A-held landing, x 275), s42 (next decision) and
                     ep 10 s53 (falling), s54 (take-off from the landing frame, x 254), s55 (K1)
  land_vs_post1.png  landing frame vs the next decision for 4 events in different zones (call 4): ep 1 s113/s114 (pit-1
                     run-up F2), ep 13 s74/s75 (gap-2-3 touchdown take-off), ep 24 s342/s343 (x 1643 F2), ep 6 s174/s175
                     (MID landing)
Usage: python work/analysis/landing/la19_pictures.py"""
import numpy as np

from lalib import HERE, load, obs_for, write_png, montage


def sheet(call, picks, name):
    d = load(call, with_state=False)
    imgs = []
    for e, s in picks:
        k = np.flatnonzero((d["episode"] == e) & (d["step"] == s))
        if len(k) == 0:
            print("missing", e, s)
            continue
        o = obs_for(d["tr"], d["rows"][k[0]:k[0] + 1])[0]
        imgs += [o[j] for j in range(4)]
    write_png(HERE / "img" / name, montage(imgs, cols=4, scale=3))
    print("wrote", name, len(imgs) // 4, "lines")


sheet(4, [(8, 40), (8, 41), (8, 42), (10, 53), (10, 54), (10, 55)], "g1_f2_vs_lft.png")
sheet(4, [(1, 113), (1, 114), (13, 74), (13, 75), (24, 342), (24, 343), (6, 174), (6, 175)], "land_vs_post1.png")
