"""Detail for Goomba-close units: W9 columns, activation along death/survivor sequences, other-level encounters."""
from fg import *  # noqa

t, res, w = load_all()
d = np.load(HERE / "s4_det.npz")
dist = np.load(HERE / "s4_dist.npy")
mtop = d["mtop"]
ep, x, a, q, rnd = t["episode"], t["x_before"], t["action"], t["q"], t["random"]
H = t["hidden"].astype(np.float64)
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
U = [432, 122, 129, 139, 228, 15, 463, 26, 181, 230]
print("centered W9 columns (only differences matter):")
print("unit   " + " ".join(f"{n:>6s}" for n in NAMES))
for u in U:
    c = W9[:, u] - W9[:, u].mean()
    print(f"{u:4d}   " + " ".join(f"{v:+6.2f}" for v in c))
print("9.bias centered:", " ".join(f"{v:+.2f}" for v in b9 - b9.mean()))

print("\nactivations along sequences (x, act, dist, air?, Qmax, units", U[:7], ")")
for e in DEATHS + [2, 10, 22]:
    r = ep_rows(t, e)
    for p in range(len(r)):
        i = r[p]
        if 240 <= x[i] <= 320:
            print(f"ep{e:2d} p{p:3d} x{x[i]:4d} {SHORT[a[i]]:4s}{'*' if rnd[i] else ' '} d{dist[i]:5.1f} "
                  f"{'air' if mtop[i] >= 0 else 'low'} Q{q[i].max():6.1f} | " + " ".join(f"{H[i, u]:5.1f}" for u in U[:7]))
    print()

# other Goomba encounters with Mario low and Goomba 3..20 px ahead
sel = (x > 450) & (dist >= 3) & (dist <= 20)
print("other-level rows with Goomba 3-20 ahead:", sel.sum(), " (Mario air unknown there)")
for u in U[:7]:
    v = H[sel, u]
    print(f"  unit {u}: frac active {np.mean(v > 0):.2f} mean {v.mean():.2f}  | same x-range no Goomba: "
          f"{H[(x > 450) & np.isnan(dist), u].mean():.2f}")
# by x-bin
for lo, hi in [(450, 600), (600, 700), (700, 760), (760, 1000), (1000, 3200)]:
    s = sel & (x >= lo) & (x < hi)
    s0 = (x >= lo) & (x < hi) & np.isnan(dist)
    if s.sum():
        print(f"  x[{lo},{hi}) n={s.sum():4d}: " + " ".join(f"{u}:{H[s, u].mean():5.1f}/{H[s0, u].mean():4.1f}" for u in U[:7]))
