"""Check full-frame identity of the touchdown frames (ep8 p20 vs ep27 p16) and the feet-66 frames."""
from fg import *  # noqa

t, res, w = load_all()
P = t["picture"].astype(int)
R = lambda e, p: ep_rows(t, e)[p]  # noqa
for (e1, p1), (e2, p2) in [((8, 20), (27, 16)), ((8, 19), (27, 15)), ((8, 18), (27, 14)), ((8, 17), (27, 13)),
                           ((11, 24), (16, 23))]:
    d = np.abs(P[R(e1, p1)] - P[R(e2, p2)])
    print(f"ep{e1} p{p1} vs ep{e2} p{p2}: max |diff| {d.max()}, differing pixels {int((d > 0).sum())}")
d = np.abs(P[R(8, 20)] - P[R(27, 16)])
ys, xs = np.nonzero(d)
print("ep8p20 vs ep27p16 differing pixels: rows", sorted(set(ys.tolist())), "cols", min(xs), "-", max(xs))
