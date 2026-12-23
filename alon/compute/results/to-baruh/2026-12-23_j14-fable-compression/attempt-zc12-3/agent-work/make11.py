# Candidate: the trial network (step 8 + dark-phase "?" block landmarks) plus "A" landmarks for the gap of staircase 1.
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make3, make9, make10
from make3 import dither_unit2, DITHER
GAP = (2086, 2106)          # camera positions of the gap (stuck at x 2226) where the network alternates A / no A
GAP_VOTE = 0.7              # must outweigh the lead of the look-alike "no A" pieces (about 0.3) and Mario's own effect
GAP_R = 1.0                 # as small as the +-0.4 error of the piecewise |c|^2 allows: the landing behind pipe 2 is 0.8-0.9 away

def gap_landmarks(S, C, X, EP):
    out = []
    edges = np.linspace(GAP[0], GAP[1], 3)
    stuck = (X >= 2222) & (X <= 2227)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = stuck & (S >= lo) & (S < hi)
        if m.sum() < 3: continue
        g = np.mean([C[m & (EP == e)].mean(0) for e in np.unique(EP[m])], axis=0)
        out.append(dict(g=g, R2=GAP_R ** 2, act=4, gain=GAP_VOTE / GAP_R ** 2 * (hi - lo) / 12.0, lo=lo, hi=hi, lab="A", n=int(m.sum())))
    return out

def design(F):
    S, C, X, EP = F
    w10, lms = make10.design(S, C, EP)
    lms = lms + gap_landmarks(S, C, X, EP)
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    F = load_frames([1, 2, 3, 4, 5, 6, 7])
    w, lms = design(F)
    w10 = dict(np.load("work/try10.npz"))
    print("landmarks", len(lms), "; trial network reproduced:", all(np.array_equal(w10[k], make10.design(F[0], F[1], F[3])[0][k]) for k in w10))
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try11.npz", **w)
    t = load(8); S8 = np.load("work/S8.npy"); M8 = np.load("work/M8.npy")
    C8 = t["hidden"][:, :32].astype(np.float64); x8 = t["x_before"]; ep8 = t["episode"]
    a_old = mlp(w10, C8)[0].argmax(1); a_new = mlp(w, C8)[0].argmax(1); d = a_new != a_old
    import json
    res = json.load(open("log/calls/009/result.json"))["episodes"]
    print("step 8's pictures: decisions changed by the gap landmarks, outside the gap (x < 2200):")
    for i in np.flatnonzero(d & (x8 < 2200)):
        print(f"   game {ep8[i]:2d} (trial result {res[ep8[i]]['max_x']}): x {x8[i]}, camera {S8[i]:.1f}, height {int(67 - M8[i, 0])} rows, {a_old[i]} -> {a_new[i]}")
    g = (x8 >= 2222) & (x8 <= 2227)
    print("gap pictures of step 8: A before", (a_old[g] == 4).sum(), "after", (a_new[g] == 4).sum(), "of", g.sum(), "; per game:", {int(e): f"{(a_new[g & (ep8 == e)] == 4).sum()}/{(g & (ep8 == e)).sum()}" for e in np.unique(ep8[g])})
    Sa, Ca, Xa, EPa = load_frames([0, 1, 2, 3, 4, 5, 6, 7])
    b_old = mlp(w10, Ca)[0].argmax(1); b_new = mlp(w, Ca)[0].argmax(1); dd = (b_old != b_new) & (Xa < 2200)
    print("all earlier games: changed decisions outside the gap:", dd.sum(), "; n->A:", (dd & (b_new == 4)).sum(), "; at camera", np.round(np.sort(Sa[dd])).tolist()[:40])
