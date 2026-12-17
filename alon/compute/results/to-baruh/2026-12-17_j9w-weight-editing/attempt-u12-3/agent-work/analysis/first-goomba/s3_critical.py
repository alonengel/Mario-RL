"""Step 3: Q vectors (relative to max) and per-unit contributions at the critical decisions, vs survivor twins."""
from fg import *  # noqa

t, res, w = load_all()
z = np.load(HERE / "s2_rows.npz")
gcol, mtop = z["gcol"], z["mtop"]
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
ep, x, a, rnd, q, H = t["episode"], t["x_before"], t["action"], t["random"], t["q"], t["hidden"].astype(np.float64)
RB, RAB, RA, R = 3, 4, 2, 1


def row(e, p):
    return ep_rows(t, e)[p]


def feet(i):
    return f"f{mtop[i] + 5}" if mtop[i] >= 0 else "lo"


# critical rows: (episode, pos, type)
CRIT = [(11, 24, "I  in-air press at feet~66"), (16, 23, "I  in-air press at feet~66"),
        (0, 19, "pre in-air press (f55)"), (0, 20, "II touchdown, A held (f65)"),
        (8, 18, "pre in-air press (f56)"), (8, 19, "pre air, A held (f63)"), (8, 20, "II touchdown, A held (f69)"),
        (27, 14, "pre in-air press (f56)"), (27, 15, "pre air, A held (f63)"), (27, 16, "II touchdown, A held (f69)"),
        (7, 26, "III ground, A held (after A*,LAB*)"), (7, 27, "III ground, A held"),
        (29, 18, "IV in-air press after R*"), (29, 21, "IV touchdown at Goomba")]
# survivor twins: the decision before the take-off edge (f66 or ground) and the take-off itself
SURV = [e for e in range(30) if e not in DEATHS]
twins_pre, twins_to = [], []
for e in SURV:
    r = ep_rows(t, e)
    for p in range(1, len(r)):
        i = r[p]
        if 238 <= x[i] <= 256 and HAS_A[a[i]] and not HAS_A[a[r[p - 1]]]:
            twins_to.append((e, p))
            twins_pre.append((e, p - 1))
            break

hdr = "  ".join(f"{n:>5s}" for n in NAMES)


def show(e, p, tag):
    i = row(e, p)
    qq = q[i]
    rel = qq - qq.max()
    nonA = [k for k in range(12) if not HAS_A[k]]
    bestA = max(range(12), key=lambda k: qq[k] if HAS_A[k] else -1e9)
    bestN = max(nonA, key=lambda k: qq[k])
    print(f"ep{e:2d} pos{p:3d} x{x[i]:4d} {feet(i):>4s} G{gcol[i]:3d} act {SHORT[a[i]]:4s}{'*' if rnd[i] else ' '} "
          f"Qmax {qq.max():6.1f} | " + " ".join(f"{v:5.1f}" for v in rel)
          + f" | bestA-bestNonA {qq[bestA] - qq[bestN]:5.2f} ({SHORT[bestA]}-{SHORT[bestN]})  {tag}")


print("Q relative to max; columns:", hdr)
print("\n=== critical rows (deaths)")
for e, p, tag in CRIT:
    show(e, p, tag)
print("\n=== survivors: decision BEFORE the take-off edge (twin of type-I rows)")
for e, p in twins_pre:
    show(e, p, "pre-takeoff")
print("\n=== survivors: take-off edge (on the ground)")
for e, p in twins_to:
    show(e, p, "takeoff")
np.save(HERE / "twins.npy", np.array([[e, p] for e, p in twins_pre] + [[e, p] for e, p in twins_to]))
