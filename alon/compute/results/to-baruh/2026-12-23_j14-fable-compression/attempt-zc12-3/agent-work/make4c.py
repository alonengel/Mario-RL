import sys, numpy as np
sys.path.insert(0, "work")
from route import *
from make3 import dither_unit2, DITHER
CALLS = [0, 1, 2, 3]
# camera intervals where A is held
ZONES = [(0, 54),       # start screen = foot of pipe 4 = top of staircase 2 (same code)
         (142, 224),    # over the first goomba, onto the brick row
         (274, 292),    # hop off the brick row, over pipe 1
         (314, 352),    # foot of pipe 1
         (466, 506),    # foot of pipe 2
         (524, 538),    # Mario is high above pipe 2 (A does nothing); same screens as the top of staircase 1
         (560, 745),    # over goomba 2 and pipe 3; kept held until just before pipe 4 (in the air, then empty ground);
                        # the same screens are the descent of staircase 1 and the foot and steps of staircase 2
         (762, 822),    # foot of pipe 4
         (846, 892),    # in the air after pipe 4; same screens as 1617-1663
         (916, 1028),   # over pit 1
         (1204, 1292),  # over pit 2
         (1374, 1458),  # past the low brick: over goombas 7/8, onto the brick row; then he runs off it onto the koopa
         (1617, 1716),  # between "?" blocks 2 and 3: up onto "?" block 3 while goombas 9/10 pass below
         (1765, 1850),  # past the low brick at 1888: over goombas 11/12
         (1954, 2046),  # past the low bricks at 2064-2096: onto the top of staircase 1 (also the stuck positions on its steps)
         (2075, 2090),  # on that top (first decision after landing): jump over the gap
         (2105, 2290),  # (still rising) ... descent of staircase 1, foot and steps of staircase 2: A held at every stuck position
         (2307, 2358)]  # top of staircase 2: a new press of A -> over the pit
S_END = 2358
BOOST = {(274, 292): 1.5}
RADIUS = (1.25, 1.3, 2.4)
SMALL = {(846, 892): 1.4, (1617, 1716): 1.4}   # radius caps: these places have look-alikes with the other action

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

if __name__ == "__main__":
    S, C, X, EP = load_frames(CALLS)
    w, lms = design(S, C, EP)
    print("landmarks", len(lms))
    check(w, ZONES, S_END, S, C, "all recorded frames:")
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try4.npz", **w)
