"""Analytic flip thresholds (no search): for a penalty  Q[a] -= d * h_u  on a set of actions, a row whose chosen
action is penalized flips when d > (Q[chosen] - Q[best unpenalized]) / h_u. Listed for the rows that matter."""
from fg import *  # noqa

t, res, w = load_all()
H = t["hidden"].astype(np.float64)
q, a, x = t["q"], t["action"], t["x_before"]
tw = np.load(HERE / "twins.npy")
n = len(tw) // 2
R = lambda e, p: ep_rows(t, e)[p]  # noqa


def thr(i, u, pen):
    c = a[i]
    if c not in pen or H[i, u] <= 0:
        return np.inf, "-"
    others = [k for k in range(12) if k not in pen]
    b = max(others, key=lambda k: q[i, k])
    return (q[i, c] - q[i, b]) / H[i, u], SHORT[b]


for u, pen, title in [(139, [2, 4, 5, 7, 9], "E1: unit 139, penalty on all A-actions"),
                      (122, [4], "E2: unit 122, penalty on R+A+B only")]:
    print(f"\n=== {title}: d* = margin / h (row flips to the named action when d > d*)")
    print(" death rows:")
    for e, ps in [(0, range(19, 26)), (7, range(26, 31)), (8, range(18, 24)), (11, range(24, 29)), (16, range(23, 28)),
                  (27, range(14, 20)), (29, range(16, 22))]:
        s = []
        for p in ps:
            i = R(e, p)
            d, b = thr(i, u, pen)
            s.append(f"p{p}:{SHORT[a[i]]}{'*' if t['random'][i] else ''} h{H[i, u]:.1f} d*{d:.2f}->{b}" if np.isfinite(d)
                     else f"p{p}:{SHORT[a[i]]}{'*' if t['random'][i] else ''} (unaffected)")
        print(f"  ep{e:2d}: " + " | ".join(s))
    print(" survivor rows (T-1, T, T+1..T+5): only finite thresholds shown")
    for (e, p) in tw[n:]:
        s = []
        for k in range(-1, 6):
            i = R(e, p + k)
            d, b = thr(i, u, pen)
            if np.isfinite(d):
                s.append(f"T{k:+d}:{SHORT[a[i]]} h{H[i, u]:.1f} d*{d:.2f}->{b}")
        if s:
            print(f"  ep{e:2d}: " + " | ".join(s))
