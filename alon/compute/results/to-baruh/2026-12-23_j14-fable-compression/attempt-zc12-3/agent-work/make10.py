# Trial: the step-8 network plus dark-phase landmarks for the jump between "?" blocks 2 and 3 (camera 1617-1716).
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make3, make9
from make3 import dither_unit2, DITHER
QB, OFFSET, QB_RADIUS, QB_BOOST = (1617, 1679), 771, 1.8, 1.5

def dark_landmarks(SB, CB, EPB):
    ds = []
    for a in (846, 858, 870, 882):
        P = CB[(SB >= a) & (SB < a + 12)]; Q = CB[(SB >= a + OFFSET) & (SB < a + OFFSET + 12)]
        d = Q.mean(0) - P.mean(0); ds.append(d / np.linalg.norm(d))
    u = np.mean(ds, 0); u /= np.linalg.norm(u)
    out = []
    edges = np.linspace(QB[0], QB[1], 6)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (SB >= lo) & (SB < hi); ref = CB[(SB >= lo - OFFSET) & (SB < hi - OFFSET)]
        if len(ref) == 0 or m.sum() == 0: continue
        dark = ((CB[m] - ref.mean(0)) @ u) > 1.2
        if dark.sum() >= 2:
            out.append(dict(g=CB[m][dark].mean(0), R2=QB_RADIUS ** 2, act=4, gain=QB_BOOST / QB_RADIUS ** 2 * (hi - lo) / 12.0, lo=lo, hi=hi, lab="A", n=int(dark.sum()), dark=True))
    return out

def design(SB, CB, EPB):
    S9, C9, X9, EP9 = load_frames(make9.CALLS_B)
    _, lms = make9.design(S9, C9, EP9)                 # the landmarks of step 8, unchanged
    lms = lms + dark_landmarks(SB, CB, EPB)
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    SB, CB, XB, EPB = load_frames([1, 2, 3, 4, 5, 6, 7])
    w, lms = design(SB, CB, EPB)
    print("landmarks", len(lms), "dark ones:", [(round(l["lo"]), l["n"]) for l in lms if l.get("dark")])
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try10.npz", **w)
    w8 = dict(np.load("log/steps/08/network.npz"))
    t = load(8); C8 = t["hidden"][:, :32].astype(np.float64); x8 = t["x_before"]; ep8 = t["episode"]
    a_old = t["q"].argmax(1); a_chk = mlp(w8, C8)[0].argmax(1); a_new = mlp(w, C8)[0].argmax(1)
    print("sanity: step-8 weights reproduce the recorded decisions of step 8:", (a_old == a_chk).mean())
    d = a_new != a_old
    print("step 8's own pictures: decisions that change:", d.sum(), "; with x < 1700:", (d & (x8 < 1700)).sum(), "; x 1700..1830:", (d & (x8 >= 1700) & (x8 < 1830)).sum(), "; x >= 1830:", (d & (x8 >= 1830)).sum())
    print("   by game (x of changed decisions):", {int(e): x8[d & (ep8 == e)].tolist()[:8] for e in np.unique(ep8[d])})
    Sa, Ca, Xa, EPa = load_frames([0, 1, 2, 3, 4, 5, 6, 7])
    b_old = mlp(w8, Ca)[0].argmax(1); b_new = mlp(w, Ca)[0].argmax(1); dd = b_old != b_new
    print("earlier games: changed decisions with camera < 1590:", (dd & (Sa < 1590)).sum(), "of", (Sa < 1590).sum(), "; 1590..1730:", (dd & (Sa >= 1590) & (Sa < 1730)).sum(), "; beyond:", (dd & (Sa >= 1730)).sum())
