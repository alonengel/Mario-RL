"""Per-unit contributions to Q[chosen]-Q[alt] at critical rows, and comparison with survivor twin groups."""
from fg import *  # noqa

t, res, w = load_all()
z = np.load(HERE / "s2_rows.npz")
gcol, mtop = z["gcol"], z["mtop"]
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
ep, x, a, rnd, q, H = t["episode"], t["x_before"], t["action"], t["random"], t["q"], t["hidden"].astype(np.float64)
tw = np.load(HERE / "twins.npy")
n = len(tw) // 2
pre = [ep_rows(t, e)[p] for e, p in tw[:n]]
to = [ep_rows(t, e)[p] for e, p in tw[n:]]
tp1 = [ep_rows(t, e)[p + 1] for e, p in tw[n:]]  # rising frame after take-off (A held)
tp2 = [ep_rows(t, e)[p + 2] for e, p in tw[n:]]


def contrib(i, c, alt):
    d = H[i] * (W9[c] - W9[alt])
    return d, b9[c] - b9[alt]


def show(i, c, alt, title, k=12):
    d, bd = contrib(i, c, alt)
    tot = d.sum() + bd
    act = np.flatnonzero(H[i] > 0)
    order = act[np.argsort(-np.abs(d[act]))]
    print(f"\n{title}: Q[{SHORT[c]}]-Q[{SHORT[alt]}] = {tot:.2f} (bias {bd:.2f}); {len(act)} active units")
    print("   unit:h:contrib  " + "  ".join(f"{u}:{H[i, u]:.1f}:{d[u]:+.2f}" for u in order[:k]))
    return d


def group_mean(rows, c, alt):
    D = np.array([contrib(i, c, alt)[0] for i in rows])
    return D.mean(0), (H[rows] > 0).mean(0), H[rows].mean(0)


crit = {"ep11p24(I)": (11, 24), "ep16p23(I)": (16, 23), "ep0p20(II)": (0, 20), "ep8p20(II)": (8, 20),
        "ep27p16(II)": (27, 16), "ep7p27(III)": (7, 27), "ep7p26(III)": (7, 26), "ep0p21": (0, 21),
        "ep8p21": (8, 21), "ep27p17": (27, 17), "ep11p25": (11, 25), "ep16p24": (16, 24)}
for name, (e, p) in crit.items():
    i = ep_rows(t, e)[p]
    show(i, a[i], 3, f"{name} x{x[i]} act {SHORT[a[i]]}")

# group comparison: union of active units
print("\n\n=== mean activation per group (units active in any of the groups) ===")
groups = {"T-1 surv (RB)": pre, "T surv (RAB)": to, "T+1 surv (RA)": tp1, "T+2 surv": tp2}
crow = {k: ep_rows(t, e)[p] for k, (e, p) in crit.items()}
units = sorted(set(np.flatnonzero((H[pre + to + tp1 + list(crow.values())] > 0).any(0))))
print("unit  " + " ".join(f"{k[:13]:>13s}" for k in groups) + " | " + " ".join(f"{k[:11]:>11s}" for k in crow))
for u in units:
    print(f"{u:4d}  " + " ".join(f"{H[g, u].mean():13.2f}" for g in groups.values()) + " | "
          + " ".join(f"{H[i, u]:11.2f}" for i in crow.values()))
print("\nQ-gap RA-RB / RAB-RB per group mean: ")
for k, g in groups.items():
    print(f"  {k:14s} n={len(g)}  RA-RB {np.mean(q[g, 2] - q[g, 3]):6.2f}  RAB-RB {np.mean(q[g, 4] - q[g, 3]):6.2f}  Qmax {np.mean(q[g].max(1)):6.1f}"
          f"  actions {[SHORT[a[i]] for i in g]}")
