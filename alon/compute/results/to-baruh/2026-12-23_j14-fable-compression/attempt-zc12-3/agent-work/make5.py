# Step 5: the step-4 network, but
#  - camera 846-892 (after pipe 4) is "no A" again (Mario may already stand on the ground there),
#  - the landmarks of the "?" block jump (1617-1716) are made from the pictures in which the blocks are in their dark
#    blink phase; only those pictures differ clearly from the look-alike place 846-892.
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
from make3 import dither_unit2, DITHER
CALLS = [0, 1, 2, 3]
ZONES = [(0, 54), (142, 224), (274, 292), (314, 352), (466, 506), (524, 538), (560, 745), (762, 822),
         (916, 1028), (1204, 1292), (1374, 1458), (1617, 1716), (1765, 1850),
         (1954, 2046), (2075, 2090), (2105, 2290), (2307, 2358)]
S_END = 2358
BOOST = {(274, 292): 1.5}
RADIUS = (1.25, 1.3, 2.4)
QB = (1617, 1716)          # the "?" block jump
OFFSET = 771               # its look-alike place is this many px earlier
QB_RADIUS = 1.8

def blink_direction(S, C):
    """Direction in code space from the look-alike place (no blocks) to the '?' block place: the blocks' contribution."""
    ds = []
    for a in (846, 858, 870, 882):
        A = C[(S >= a) & (S < a + 12)]; B = C[(S >= a + OFFSET) & (S < a + OFFSET + 12)]
        d = B.mean(0) - A.mean(0); ds.append(d / np.linalg.norm(d))
    u = np.mean(ds, 0); return u / np.linalg.norm(u)

def design(S, C, EP, zones=ZONES, s_end=S_END):
    lms = make_landmarks(zones, s_end, S, C, EP)
    u = blink_direction(S, C)
    for l in lms:
        for (a, b), g in BOOST.items():
            if l["lo"] >= a and l["hi"] <= b: l["boost"] = g
        if l["lo"] >= QB[0] and l["hi"] <= QB[1]:
            m = (S >= l["lo"]) & (S < l["hi"])
            ref = C[(S >= l["lo"] - OFFSET) & (S < l["hi"] - OFFSET)]
            if len(ref) and m.sum():
                p = (C[m] - ref.mean(0)) @ u
                dark = p > 1.2                      # clearly on the "blocks visible and dark" side
                if dark.sum() >= 2:
                    l["g"] = C[m][dark].mean(0); l["n"] = int(dark.sum()); l["dark"] = True
    lms = set_radii(lms, factor=RADIUS[0], rmin=RADIUS[1], rmax=RADIUS[2])
    for l in lms:
        if l.get("dark"):
            l["gain"] *= l["R2"] / QB_RADIUS ** 2; l["R2"] = QB_RADIUS ** 2
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    S, C, X, EP = load_frames(CALLS)
    w, lms = design(S, C, EP)
    print("landmarks", len(lms), " dark-phase landmarks:", [(round(l["lo"]), l["n"]) for l in lms if l.get("dark")])
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try5.npz", **w)
    Sa, Ca, Xa, EPa = load_frames([1, 2, 3, 4])
    q, h2 = mlp(w, Ca); act = q.argmax(1)
    def games(m): return "%d/%d" % (len([e for e in np.unique(EPa[m]) if (act[m & (EPa == e)] == 4).any()]), len(np.unique(EPa[m])))
    print("games with an A between pipe 4 and pit 1 (camera 826..912):", games((Sa >= 826) & (Sa < 912)))
    for a, b in ((1600, 1617), (1617, 1640), (1640, 1665), (1665, 1716)):
        m = (Sa >= a) & (Sa < b); print(f"camera {a}..{b}: A in {(act[m] == 4).sum()} of {m.sum()} recorded pictures")
    t = load(4); S4 = np.load("work/S4.npy"); C4 = t["hidden"][:, :32].astype(np.float64)
    q4, _ = mlp(w, C4); d = q4.argmax(1) != t["q"].argmax(1)
    out = d & ((S4 < 826) | (S4 > 912)) & ((S4 < 1590) | (S4 > 1720))
    print("decisions differing from step 4 on its own pictures, outside 826..912 and 1590..1720:", out.sum(), "at", np.round(np.sort(S4[out])[:20]).tolist())
