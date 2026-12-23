"""Codes recorded while Mario stands in the valley behind the first stairs (x 2224-2228): cycle length, templates."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples
np.set_printoptions(linewidth=250, suppress=True, precision=2)
STAYS = [(3, 11), (4, 12), (5, 7), (5, 12), (5, 13), (5, 1)]
frames = {}
for c, g in STAYS:
    t = load_trace(c)
    m = np.flatnonzero((t["episode"] == g) & (t["x_before"] >= 2224) & (t["x_before"] <= 2228))
    frames[(c, g)] = (t["step"][m], t["hidden"][m, :32].astype(float), t["action"][m])
if __name__ == "__main__":
    st, code, act = frames[(5, 7)]
    c0 = code[10:330]
    for lag in (4, 6, 8, 10, 12, 16, 24):
        d = np.linalg.norm(c0[lag:] - c0[:-lag], axis=1).mean()
        print(f"mean code change over {lag:2d} decisions: {d:.3f}")
    T, info = [], []
    for key, (st, code, act) in frames.items():
        n = min(len(st), 200)
        for ph in range(8):
            sel = (st[:n] % 8 == ph) & (np.arange(n) >= 6)
            if sel.sum() >= 3:
                tpl = code[:n][sel].mean(0)
                T.append(tpl); info.append((key, ph, int(sel.sum()), float(np.sqrt(((code[:n][sel] - tpl) ** 2).sum(1).mean()))))
    T = np.array(T)
    print("templates", len(T), "| scatter inside a (stay, phase) group: median", round(float(np.median([i[3] for i in info])), 2), "max", round(max(i[3] for i in info), 2))
    call, ep, s, code = samples([0, 1, 2, 3, 4, 5])
    early = s < 1400
    dmin = np.array([np.linalg.norm(code[early] - tpl, axis=1).min() for tpl in T])
    print("distance from each template to the nearest recorded decision of the proven part: min", dmin.min().round(2), "median", np.median(dmin).round(2))
    print("per stay: number of templates, min distance to proven part:", {str(k): (sum(1 for i in info if i[0] == k), round(float(min([d for d, i in zip(dmin, info) if i[0] == k] or [9.0])), 2)) for k in frames})
    # how well do the templates of the OTHER stays cover a stay's first 200 decisions with radius 0.6?
    for key, (st, code_, act) in frames.items():
        others = np.array([tpl for tpl, i in zip(T, info) if i[0] != key])
        d = np.linalg.norm(code_[6:200][:, None] - others[None], axis=2).min(1)
        runs = "".join("1" if v < 0.6 else "0" for v in d).split("0")
        print(f"stay {key}: decisions within 0.6 of another stay's template: {(d < 0.6).mean():.2f}, within 0.8: {(d < 0.8).mean():.2f}; longest run within 0.6: {max(len(r) for r in runs)}")
    np.save("work/valley_T2.npy", T); np.save("work/valley_dmin.npy", dmin)
