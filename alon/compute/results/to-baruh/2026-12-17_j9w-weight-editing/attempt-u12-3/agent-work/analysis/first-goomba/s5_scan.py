"""Selectivity scan (statistics only): units active at the rows where a release is needed but quiet where A must
stay (survivor take-off T, survivor rise T+1..T+5, and the death rows right after the wanted release)."""
from fg import *  # noqa

t, res, w = load_all()
H = t["hidden"].astype(np.float64)
x = t["x_before"]
tw = np.load(HERE / "twins.npy")
n = len(tw) // 2
R = lambda e, p: ep_rows(t, e)[p]  # noqa
T = [R(e, p) for e, p in tw[n:]]
RISE = [R(e, p + k) for e, p in tw[n:] for k in range(1, 6)]
PRE = [R(e, p) for e, p in tw[:n]]
relC = {"ep0p21": R(0, 21), "ep7p27": R(7, 27), "ep8p21": R(8, 21), "ep11p25": R(11, 25), "ep16p24": R(16, 24), "ep27p17": R(27, 17)}
pressC = {"ep0p22": R(0, 22), "ep7p28": R(7, 28), "ep8p22": R(8, 22), "ep11p26": R(11, 26), "ep16p25": R(16, 25), "ep27p18": R(27, 18)}
relB = {"ep0p20": R(0, 20), "ep8p20": R(8, 20), "ep27p16": R(27, 16), "ep11p24": R(11, 24), "ep16p23": R(16, 23)}
alive = np.flatnonzero((H > 0).any(0))


def table(target, keep_extra, title):
    print(f"\n=== {title}")
    print("unit  min/mean target | max T  max RISE  max extra | frac active whole trace | target values")
    out = []
    for u in alive:
        tv = np.array([H[i, u] for i in target.values()])
        kT, kR = H[T, u].max(), H[RISE, u].max()
        kE = max(H[i, u] for i in keep_extra.values()) if keep_extra else 0.0
        out.append((tv.min() - max(kT, kR, kE), u, tv, kT, kR, kE))
    out.sort(key=lambda r: -r[0])
    for s, u, tv, kT, kR, kE in out[:12]:
        print(f"{u:4d}  {tv.min():5.1f}/{tv.mean():5.1f} | {kT:5.1f} {kR:7.1f} {kE:9.1f} | {np.mean(H[:, u] > 0):.3f} | "
              + " ".join(f"{v:5.1f}" for v in tv))
    # also: best by mean target minus mean keep (softer)
    out2 = sorted(out, key=lambda r: -(r[2].mean() - max(H[T, r[1]].mean(), H[RISE, r[1]].mean())))
    print("  softer ranking (mean target - mean keep):", [(u, round(tv.mean(), 1), round(H[T, u].mean(), 1), round(H[RISE, u].mean(), 1))
                                                         for s, u, tv, kT, kR, kE in out2[:8]])


table(relC, pressC, "release on first ground row c (keep: T, RISE, c+1)")
table(relB, {}, "release on last airborne row (keep: T, RISE)")
print("\nunit 139 values: T rows", np.round(H[T, 139], 1), "\n PRE rows", np.round(H[PRE, 139], 1))
