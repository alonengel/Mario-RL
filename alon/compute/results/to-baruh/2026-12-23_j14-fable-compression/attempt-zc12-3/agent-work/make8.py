# Step 7: exactly the landmarks of step 3 (camera 0..1830) plus weak landmarks for the staircases (camera 1830..2358).
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make3
from make3 import dither_unit2, DITHER
CALLS_B = [3, 4, 5, 6]
JOIN = 1830
# A is held in these camera intervals of the new part. They repeat the actions of the look-alike pipe section
# (camera - 1540): 466-506 A | 506-560 no A | 560-652 A | 652-762 no A | 762-822 A.
ZONES_B = [(2307, 2358)]     # top of staircase 2: after "no A" on its steps this is a new press -> over the pit
B_FROM = 2240                # new landmarks only for camera 2240..2358 (foot, steps and top of staircase 2)
S_END = 2358
ZONES = make3.ZONES + ZONES_B
WEAK = 0.3                   # vote of the new landmarks relative to the old ones

def design(SB, CB, EPB, gap=True):
    S3, C3, X3, EP3 = load_frames(make3.CALLS)
    _, lms3 = make3.design(S3, C3, EP3)          # identical to the network of step 3 (radii and votes included)
    B = [l for l in make_landmarks(ZONES_B, S_END, SB, CB, EPB) if l["lo"] >= B_FROM - 6]
    B = set_radii(B, factor=make3.RADIUS[0], rmin=make3.RADIUS[1], rmax=make3.RADIUS[2])
    for l in B: l["gain"] *= WEAK
    lms = lms3 + B
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    SB, CB, XB, EPB = load_frames(CALLS_B)
    w3 = dict(np.load("log/steps/03/network.npz"))
    Sa, Ca, Xa, EPa = load_frames([0, 1, 2, 3, 4, 5, 6])
    q3, _ = mlp(w3, Ca); a3 = q3.argmax(1)
    for gap in (True,):
        w, lms = design(SB, CB, EPB, gap=gap)
        q, h2 = mlp(w, Ca); act = q.argmax(1)
        d = (act != a3) & (Sa < JOIN)
        print(f"landmarks {len(lms)}; decisions differing from the step-3 network on all recorded pictures with camera < 1830: {d.sum()} of {(Sa < JOIN).sum()}; at camera:", np.round(np.sort(Sa[d])).tolist()[:40])
        m = (Xa >= 2222) & (Xa <= 2227)
        print("     stuck in the gap: A in", (act[m] == 4).sum(), "of", m.sum(), "; by camera:", {int(lo): f"{(act[m & (Sa >= lo) & (Sa < lo + 6)] == 4).sum()}/{(m & (Sa >= lo) & (Sa < lo + 6)).sum()}" for lo in range(2082, 2118, 6)})
        for xs in (2130, 2146, 2162, 2354, 2386, 2402):
            k = (Xa >= xs - 2) & (Xa <= xs + 1)
            print(f"     x={xs}: A {(act[k]==4).sum()}/{k.sum()}", end=";")
        k = (Sa >= 2285) & (Sa < 2305); print("  camera 2285..2305: A", (act[k] == 4).sum(), "/", k.sum(), end=";"); k = (Sa >= 2310) & (Sa < 2358); print("  camera 2310..2358: A", (act[k] == 4).sum(), "/", k.sum())
        if gap: np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try8.npz", **w)
