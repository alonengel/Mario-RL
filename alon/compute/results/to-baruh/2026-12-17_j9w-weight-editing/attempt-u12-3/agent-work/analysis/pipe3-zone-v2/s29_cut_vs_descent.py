"""Units at the press+1 cut rows (want: hold A) versus the late-descent rows just before a successful ground take-off
(want: keep A released), both calls. Prints the units with the largest difference of means between the two groups,
and every unit's values per row for the top ones."""
import numpy as np

from p3c import HERE, SHORT, load_trace, exact_hidden

CUT = [(1, 1, 61), (1, 13, 58), (1, 23, 70), (1, 8, 64)]
DESC = [(1, 10, 102), (1, 21, 85), (0, 21, 85), (0, 17, 66), (0, 22, 123), (0, 6, 168), (0, 10, 270), (1, 15, 60), (0, 15, 60)]
data = {}
for call in (0, 1):
    t, _ = load_trace(call)
    rows, h, q = exact_hidden(call)
    P = np.load(HERE / f"lab_{call:03d}.npz")
    data[call] = (t, {r: j for j, r in enumerate(rows)}, h, P)


def get(c, e, p):
    t, j_of, h, P = data[c]
    i = np.flatnonzero(t["episode"] == e)[p]
    return h[j_of[i]].astype(np.float64), t["x_before"][i], "GUDA?"[P["phase"][i]], P["f"][i], SHORT[t["action"][i]]


Hc = np.array([get(*k)[0] for k in CUT])
Hd = np.array([get(*k)[0] for k in DESC])
diff = Hc.mean(0) - Hd.mean(0)
order = np.argsort(-np.abs(diff))[:14]
print("units with the largest mean difference (cut rows minus late-descent rows):")
print("  " + " ".join(f"u{u}:{diff[u]:+.1f}" for u in order))
print("\nrow                 x  ph  f  act  " + " ".join(f"{u:>5d}" for u in order))
for lab, keys in (("CUT ", CUT), ("DESC", DESC)):
    for c, e, p in keys:
        hh, x, ph, f, a = get(c, e, p)
        print(f"{lab} c{c} e{e:2d} p{p:3d} {x:4d}  {ph} {f:2d} {a:>4s}  " + " ".join(f"{hh[u]:5.1f}" for u in order))
mn_c, mx_d = Hc.min(0), Hd.max(0)
sep = np.flatnonzero((mn_c > mx_d + 0.5))
print("\nunits with min(cut) > max(desc): " + " ".join(f"u{u}(cut>={mn_c[u]:.1f}, desc<={mx_d[u]:.1f})" for u in sep))
sep2 = np.flatnonzero((Hc.max(0) + 0.5 < Hd.min(0)))
print("units with max(cut) < min(desc): " + " ".join(f"u{u}(cut<={Hc.max(0)[u]:.1f}, desc>={Hd.min(0)[u]:.1f})" for u in sep2))
