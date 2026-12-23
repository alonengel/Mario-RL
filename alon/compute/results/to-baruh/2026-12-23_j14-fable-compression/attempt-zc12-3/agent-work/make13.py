# Trial 13: the step-9 network plus two dark-phase "no A" landmarks just before the "?" block jump (camera 1593-1617),
# so that A is released there also when the blocks are dark, and the jump at 1617+ is a new press.
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make3, make9, make10, make11, make12
from make3 import dither_unit2, DITHER
PRE = (1584, 1602)

def design(F):
    S, C, X, EP = F
    _, lms = make12.design(F)
    ds = []
    for a in (846, 858, 870, 882):
        P = C[(S >= a) & (S < a + 12)]; Q = C[(S >= a + make10.OFFSET) & (S < a + make10.OFFSET + 12)]
        d = Q.mean(0) - P.mean(0); ds.append(d / np.linalg.norm(d))
    u = np.mean(ds, 0); u /= np.linalg.norm(u)
    extra = []
    edges = np.linspace(PRE[0], PRE[1], 3)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (S >= lo) & (S < hi); ref = C[(S >= lo - make10.OFFSET) & (S < hi - make10.OFFSET)]
        dark = ((C[m] - ref.mean(0)) @ u) > 1.2
        if dark.sum() >= 2:
            extra.append(dict(g=C[m][dark].mean(0), R2=make10.QB_RADIUS ** 2, act=3, gain=make10.QB_BOOST / make10.QB_RADIUS ** 2 * (hi - lo) / 12.0, lo=lo, hi=hi, lab="n", n=int(dark.sum()), dark=True))
    lms = lms + extra
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    F = load_frames([1, 2, 3, 4, 5, 6, 7])
    w, lms = design(F)
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try13.npz", **w)
    w9 = dict(np.load("log/steps/09/network.npz"))
    print("landmarks", len(lms), "new:", [(round(l["lo"]), round(l["hi"]), l["lab"], l["n"]) for l in lms[-2:]])
    t = load(12); C = t["hidden"][:, :32].astype(np.float64); x = t["x_before"]; ep = t["episode"]
    a_old = mlp(w9, C)[0].argmax(1); a_new = mlp(w, C)[0].argmax(1); d = a_old != a_new
    print("sanity (step-9 weights reproduce its decisions):", (a_old == t["q"].argmax(1)).mean())
    print("step 9's pictures: decisions changed:", d.sum(), "; outside x 1690..1760:", (d & ((x < 1690) | (x > 1760))).sum())
    for e in np.unique(ep[d]):
        print(f"   game {e}: " + ", ".join(f"x{x[i]} {a_old[i]}->{a_new[i]}" for i in np.flatnonzero(d & (ep == e))))
    Sa, Ca, Xa, EPa = load_frames([0, 1, 2, 3, 4, 5, 6, 7, 8])
    dd = mlp(w9, Ca)[0].argmax(1) != mlp(w, Ca)[0].argmax(1)
    print("earlier games: changed decisions with camera < 1560:", (dd & (Sa < 1560)).sum(), "; 1560..1640:", (dd & (Sa >= 1560) & (Sa < 1640)).sum(), "; beyond 1640:", (dd & (Sa >= 1640)).sum())
