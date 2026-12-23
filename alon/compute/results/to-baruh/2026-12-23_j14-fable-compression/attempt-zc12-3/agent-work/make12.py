# Trial 12: the gap-fix trial network; the piece 2582-2594 of the last "no A" stretch is split, its second half
# (2588-2594) becomes "A": the jump over the final goomba pair starts 6 px earlier. Nothing else is rebuilt.
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make3, make9, make10, make11
from make3 import dither_unit2, DITHER

def design(F):
    S, C, X, EP = F
    _, lms = make11.design(F)
    out = []
    for l in lms:
        if abs(l["lo"] - 2582) < 1.5 and l["lab"] == "n" and l["hi"] > 2590:
            for lo, hi, lab in ((l["lo"], 2588.0, "n"), (2588.0, l["hi"], "A")):
                m = (S >= lo) & (S < hi)
                g = np.mean([C[m & (EP == e)].mean(0) for e in np.unique(EP[m])], axis=0)
                out.append(dict(l, g=g, lo=lo, hi=hi, lab=lab, act=4 if lab == "A" else 3, gain=l["gain"] * (hi - lo) / (l["hi"] - l["lo"]), n=int(m.sum())))
        else:
            out.append(l)
    w = build(out, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, out

if __name__ == "__main__":
    F = load_frames([1, 2, 3, 4, 5, 6, 7])
    w, lms = design(F)
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try12.npz", **w)
    w11 = dict(np.load("work/try11.npz"))
    print("landmarks", len(lms), [(round(l["lo"]), round(l["hi"]), l["lab"], l["n"]) for l in lms if 2560 <= l["lo"] < 2630])
    for call in (8, 10):
        t = load(call); C = t["hidden"][:, :32].astype(np.float64); x = t["x_before"]; ep = t["episode"]
        a_old = mlp(w11, C)[0].argmax(1); a_new = mlp(w, C)[0].argmax(1); d = a_old != a_new
        print(f"call {call}: decisions changed: {d.sum()}:", [(int(ep[i]), int(x[i]), int(a_old[i]), int(a_new[i])) for i in np.flatnonzero(d)][:20])
