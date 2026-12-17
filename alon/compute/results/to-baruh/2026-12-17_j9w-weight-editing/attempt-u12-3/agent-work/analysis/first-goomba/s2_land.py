"""Mario feet-row estimate (top of air blob + 5; ground line ~72) around the Goomba jump, deaths + survivors."""
from fg import *  # noqa

t, res, w = load_all()
z = np.load(HERE / "s2_rows.npz")
gcol, mbot, mtop = z["gcol"], z["mbot"], z["mtop"]
ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
for e in DEATHS + [1, 2, 9, 10, 13, 22]:
    r = ep_rows(t, e)
    xs = x[r]
    i0 = max(0, int(np.argmax(xs >= 195)))
    over = np.flatnonzero(xs > 320)
    i1 = int(over[0]) + 1 if len(over) else len(r)
    s = []
    for p in range(i0, i1):
        i = r[p]
        feet = (mtop[i] + 5) if mtop[i] >= 0 else None
        s.append(f"{p}:{x[i]}:{SHORT[a[i]]}{'*' if rnd[i] else ''}:{'f' + str(feet) if feet else 'lo'}:G{gcol[i]}")
    print(f"ep {e:2d}: " + "  ".join(s))
