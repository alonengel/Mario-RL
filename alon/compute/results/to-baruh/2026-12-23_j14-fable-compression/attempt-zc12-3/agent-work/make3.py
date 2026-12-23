import sys, numpy as np
sys.path.insert(0, "work")
from route import *
CALLS = [0, 1, 2]
# camera intervals where A is held (panorama coordinates)
ZONES = [(0, 54),       # start screen = same code as the foot of pipe 4
         (142, 224),    # over the first goomba, onto the brick row
         (274, 292),    # hop off the brick row, over pipe 1
         (314, 352),    # foot of pipe 1
         (466, 506),    # foot of pipe 2 (as in step 1: Mario touches the face and climbs it)
         (560, 652),    # over the second goomba and over pipe 3
         (762, 822),    # foot of pipe 4
         (916, 1028),   # over pit 1 (held a little longer: the end looks like the start of the last interval)
         (1204, 1292),  # over pit 2
         (1374, 1458),  # just past the low brick: over goombas 7 and 8, landing on the brick row at x 1600-1632
         (1494, 1580),  # 120 px later = first decision after that landing: from the bricks onto the high "?" block
         (1679, 1716),  # Mario is in the air here; these screens look like those of interval 1374-1458, so same action
         (1765, 1830)]  # after dropping from the "?" block: over the next two goombas
S_END = 1830
BOOST = {(274, 292): 1.5}
RADIUS = (1.25, 1.3, 2.4)   # radius = 1.25 x local landmark spacing, between 1.3 and 2.4 (sharper than before: fewer look-alike votes)
DITHER = dict(dims=list(range(0, 32, 2)), signs=[1, -1] * 8, tau=1.0, gain=0.15)

def dither_unit2(w, k, dims, signs, tau):
    for i, s in zip(dims, signs):
        for j, c in zip(range(4), (1.0, -2.0, 2.0, -2.0)):
            w["3.weight"][k, 8 * i + j] = s * c
            w["3.weight"][k, 8 * i + 4 + j] = s * c
    w["3.bias"][k] = -tau

def design(S, C, EP, zones=ZONES, s_end=S_END):
    lms = make_landmarks(zones, s_end, S, C, EP)
    for l in lms:
        for (a, b), g in BOOST.items():
            if l["lo"] >= a and l["hi"] <= b: l["boost"] = g
    lms = set_radii(lms, factor=RADIUS[0], rmin=RADIUS[1], rmax=RADIUS[2])
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]
    w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    S, C, X, EP = load_frames(CALLS)
    w, lms = design(S, C, EP)
    print("landmarks", len(lms), " single-frame landmarks:", sum(l["n"] == 1 for l in lms))
    check(w, ZONES, S_END, S, C, "all frames of calls 0 and 1:")
    a = np.abs(C[:, DITHER["dims"]])
    zig = ((a - 2 * np.maximum(a - 1, 0) + 2 * np.maximum(a - 2, 0) - 2 * np.maximum(a - 3, 0)) * np.array(DITHER["signs"])).sum(1)
    print("fallback unit: percentiles 10/50/80/90:", np.percentile(zig, [10, 50, 80, 90]), " fraction above tau:", (zig > DITHER["tau"]).mean())
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try2.npz", **w)
