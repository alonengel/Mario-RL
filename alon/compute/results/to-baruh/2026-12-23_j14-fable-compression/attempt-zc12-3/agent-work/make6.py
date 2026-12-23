# Step 6: the step-3 network (best so far) with a few changes whose pieces do not move its other interval edges.
#   group A (camera < 1292): exactly the landmark pieces of step 3 (same pictures: calls 0-2), two label changes;
#   group B (camera >= 1292): rebuilt from all recorded games, with the new intervals.
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make3
from make3 import dither_unit2, DITHER
CALLS_B = [1, 2, 3, 4, 5]
JOIN = 1292
# A is held in these camera intervals
ZONES_A = [(0, 54), (142, 224), (274, 292), (314, 352),
           (466, 492.7),     # foot of pipe 2 (ends one piece earlier than in step 3: release while he rises over the pipe)
           (506, 538.4),     # on top of pipe 2 (if he landed there after a standing jump): jump from the top;
                             # when he flies over the pipe (normal case) A does nothing here.
                             # The same screens are the top of staircase 1 -> jump over its gap.
           (560, 652), (762, 822), (916, 1028), (1204, 1292)]
ZONES_B = [(1204, 1292),
           (1378, 1462),     # past the low brick: over goombas 7/8 onto the brick row (4 px later than before)
           (1498, 1584),     # 120 px later, first decision after that landing: from the bricks onto the high "?" block
           (1617, 1716),     # (dark-phase landmarks) between "?" blocks 2 and 3 onto block 3
           (1765, 1850),     # past the low brick at 1888: over goombas 11/12
           (2006, 2048),     # stuck positions on the steps of staircase 1 (same screens as the foot of pipe 2)
           (2059, 2091),     # top of staircase 1 (same screens as the top of pipe 2): over the gap
           (2302, 2358)]     # top of staircase 2 (same screens as the foot of pipe 4): over the pit
S_END = 2358
ZONES = ZONES_A[:-1] + ZONES_B
RADIUS = make3.RADIUS
QB, OFFSET, QB_RADIUS = (1617, 1716), 771, 1.8
WEAK_FROM, WEAK = 1990, 0.3
OMIT = (2088, 2125)

def label(x, zones):
    return "A" if any(a <= x < b for a, b in zones) else "n"

def design(SB, CB, EPB):
    S3, C3, X3, EP3 = load_frames(make3.CALLS)
    _, lms3 = make3.design(S3, C3, EP3)
    A = [dict(l) for l in lms3 if l["hi"] <= JOIN + 0.01]
    for l in A:
        lab = label(0.5 * (l["lo"] + l["hi"]), ZONES_A)
        l["lab"] = lab; l["act"] = 4 if lab == "A" else 3
        l.pop("boost", None)
        if l["lo"] >= 274 and l["hi"] <= 292: l["boost"] = 1.5
    B = [l for l in make_landmarks(ZONES_B, S_END, SB, CB, EPB) if l["lo"] >= JOIN - 0.01]
    B = [l for l in B if not (OMIT[0] <= l["lo"] < OMIT[1])]   # no landmarks in the gap of staircase 1: its screens are those of the
                                                                # landing behind pipe 2 and would shift that press
    # dark-phase landmarks for the "?" block jump
    ds = []
    for a in (846, 858, 870, 882):
        P = CB[(SB >= a) & (SB < a + 12)]; Q = CB[(SB >= a + OFFSET) & (SB < a + OFFSET + 12)]
        d = Q.mean(0) - P.mean(0); ds.append(d / np.linalg.norm(d))
    u = np.mean(ds, 0); u /= np.linalg.norm(u)
    for l in B:
        if l["lo"] >= QB[0] and l["hi"] <= QB[1]:
            m = (SB >= l["lo"]) & (SB < l["hi"]); ref = CB[(SB >= l["lo"] - OFFSET) & (SB < l["hi"] - OFFSET)]
            if len(ref) and m.sum():
                dark = ((CB[m] - ref.mean(0)) @ u) > 1.2
                if dark.sum() >= 2: l["g"] = CB[m][dark].mean(0); l["n"] = int(dark.sum()); l["dark"] = True
    lms = set_radii(A + B, factor=RADIUS[0], rmin=RADIUS[1], rmax=RADIUS[2])
    for l in lms:
        if l.get("dark"):
            l["gain"] *= l["R2"] / QB_RADIUS ** 2; l["R2"] = QB_RADIUS ** 2
        if l["lo"] >= WEAK_FROM:
            l["gain"] *= WEAK      # the staircases look like the pipe section: their landmarks only have to beat the
                                   # fallback unit, and must not move the interval edges of the pipe section
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    SB, CB, XB, EPB = load_frames(CALLS_B)
    w, lms = design(SB, CB, EPB)
    print("landmarks", len(lms))
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try6.npz", **w)
    t = load(3); S3 = np.load("work/S3.npy"); C = t["hidden"][:, :32].astype(np.float64)
    q, _ = mlp(w, C); act = q.argmax(1); old = t["q"].argmax(1)
    d = act != old
    print("decisions differing from step 3 on its own pictures:", d.sum(), "of", len(act))
    for a, b in ((0, 490), (490, 541), (541, 1290), (1290, 1600), (1600, 1850), (1850, 2400)):
        m = (S3 >= a) & (S3 < b); print(f"   camera {a}..{b}: {(d & m).sum()} of {m.sum()}", np.round(np.sort(S3[d & m])[:14]).tolist() if a in (0, 541) else "")
    for call in (1, 2, 3):
        tt = load(call); SS = np.load(f"work/S{call}.npy"); CC = tt["hidden"][:, :32].astype(np.float64)
        qq, _ = mlp(w, CC); aa = qq.argmax(1); oo = tt["q"].argmax(1)
        print(f"   call {call}: critical edges, pictures with a different decision than the network of that call:", {e: int(((aa != oo) & (SS >= e - 10) & (SS < e + 10)).sum()) for e in (142, 274, 292, 466, 560, 762, 916, 1204)})
