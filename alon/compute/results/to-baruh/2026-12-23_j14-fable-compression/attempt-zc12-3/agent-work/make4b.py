# step-3 labels + question-block jump, with small radii for the look-alike A landmarks
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make3
from make3 import dither_unit2, DITHER, BOOST
CALLS = [0, 1, 2, 3]
ZONES = [(0, 54), (142, 224), (274, 292), (314, 352), (466, 506), (560, 652), (762, 822),
         (846, 892),    # in the air after pipe 4; same screens as 1617-1663
         (916, 1028), (1204, 1292), (1374, 1458),
         (1617, 1716),  # between "?" blocks 2 and 3: up onto "?" block 3
         (1765, 1850)]
S_END = 1850
RADIUS = (1.25, 1.3, 2.4)
SMALL = {(846, 892): 1.4, (1617, 1716): 1.4}      # radius cap for these intervals

def design(S, C, EP, zones=ZONES, s_end=S_END):
    lms = make_landmarks(zones, s_end, S, C, EP)
    for l in lms:
        for (a, b), g in BOOST.items():
            if l["lo"] >= a and l["hi"] <= b: l["boost"] = g
    lms = set_radii(lms, factor=RADIUS[0], rmin=RADIUS[1], rmax=RADIUS[2])
    for l in lms:
        for (a, b), r in SMALL.items():
            if l["lo"] >= a and l["hi"] <= b and l["R2"] > r * r:
                l["gain"] *= l["R2"] / (r * r); l["R2"] = r * r
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms
