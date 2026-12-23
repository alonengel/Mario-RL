# Step 8: the step-7 network (= step 3 up to camera 1830) with two changes on the staircases.
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make3
from make3 import dither_unit2, DITHER
CALLS_B = [3, 4, 5, 6, 7]
ZONES_B = [(2285, 2358),     # top of staircase 2: the press comes 22 px earlier than in step 7 (Mario stands further right on
                             # the screen after climbing by hops than I had assumed: x - camera = 133..155)
           (2594, 2622)]     # past the low block row at x 2688-2752 (take-off x ~2731-2750): over the last two goombas
PIECES = [(2240, 2358),      # new landmarks only in these camera ranges
          (2500, 2622)]      # "no A" under the block row (2500-2594), then the press
S_END = 2622
ZONES = make3.ZONES + ZONES_B
WEAK = 0.3

def design(SB, CB, EPB, weak_gap=WEAK):
    S3, C3, X3, EP3 = load_frames(make3.CALLS)
    _, lms3 = make3.design(S3, C3, EP3)
    B = [l for l in make_landmarks(ZONES_B, S_END, SB, CB, EPB) if any(a - 6 <= l["lo"] and l["hi"] <= b + 0.01 for a, b in PIECES)]
    B = set_radii(B, factor=make3.RADIUS[0], rmin=make3.RADIUS[1], rmax=make3.RADIUS[2])
    for l in B: l["gain"] *= (weak_gap if l["hi"] <= 2110 else WEAK)
    lms = lms3 + B
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    SB, CB, XB, EPB = load_frames(CALLS_B)
    w, lms = design(SB, CB, EPB)
    print("landmarks", len(lms), "new:", [(round(l["lo"]), round(l["hi"]), l["lab"], l["n"]) for l in lms[-14:] if l["lo"] >= 2080])
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try9.npz", **w)
    w7 = dict(np.load("log/steps/07/network.npz"))
    for calls, name in (([7], "the games of step 7"), ([0, 1, 2, 3, 4, 5, 6], "all earlier games")):
        Sa, Ca, Xa, EPa = load_frames(calls)
        a7 = mlp(w7, Ca)[0].argmax(1); a9 = mlp(w, Ca)[0].argmax(1)
        d = a7 != a9
        print(f"{name}: decisions differing from the step-7 network: camera < 2080: {(d & (Sa < 2080)).sum()} of {(Sa < 2080).sum()} at {np.round(np.sort(Sa[d & (Sa < 2080)])).tolist()[:30]}; camera 2080..2125: {(d & (Sa >= 2080) & (Sa < 2125)).sum()}; 2125..2240: {(d & (Sa >= 2125) & (Sa < 2240)).sum()}; 2240..2360: {(d & (Sa >= 2240) & (Sa < 2360)).sum()}; beyond: {(d & (Sa >= 2360)).sum()}")
        if calls == [7]:
            g = (Xa >= 2222) & (Xa <= 2227)
            print("   gap pictures: A in", (a9[g] == 4).sum(), "of", g.sum(), " per game:", {int(e % 1000): f"{(a9[g & (EPa == e)] == 4).sum()}/{(g & (EPa == e)).sum()}" for e in np.unique(EPa[g])})
            for e in (11, 14, 27, 28):
                m = np.flatnonzero((EPa == 7000 + e) & (Xa >= 2400) & (Xa <= 2470))
                print(f"   ep{e} staircase 2: x/camera/new action:", " ".join(f"{Xa[i]}/{Sa[i]:.0f}/{a9[i]}" for i in m[-11:]))
        m = np.flatnonzero((Sa >= 2490) & (Sa < 2625))
        print("   camera 2490..2625 (x/camera/new action), by game:")
        for e in np.unique(EPa[m]):
            k = m[EPa[m] == e]; print(f"      {e}: " + " ".join(f"{Xa[i]}/{Sa[i]:.0f}/{a9[i]}" for i in k))
