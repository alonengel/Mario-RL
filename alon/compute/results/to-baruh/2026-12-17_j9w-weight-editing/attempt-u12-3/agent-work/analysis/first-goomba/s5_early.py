"""The earlier (pre-Goomba) jump: where/when do episodes take off between x 120 and 230, how long is A held, and
when does that arc end relative to the Goomba trigger (x~242-250)? Margins at the deaths' early take-offs."""
from fg import *  # noqa

t, res, w = load_all()
d = np.load(HERE / "s4_det.npz")
mtop = d["mtop"]
ep, x, a, q, rnd = t["episode"], t["x_before"], t["action"], t["q"], t["random"]
H = t["hidden"].astype(np.float64)
info = {r["episode"]: r for r in res["episodes"]}
print("ep fate | early A-edges in x[120,235]: pos x act held | first ground-band frame after the arc (x)")
for e in range(30):
    r = ep_rows(t, e)
    out = []
    for p in range(1, len(r)):
        i = r[p]
        if 120 <= x[i] <= 235 and HAS_A[a[i]] and not HAS_A[a[r[p - 1]]]:
            k, run = p, 0
            while k < len(r) and HAS_A[a[r[k]]]:
                run += 1
                k += 1
            # did an arc follow? (air blob within next 3 rows) and when did it end
            arc = [mtop[r[j]] for j in range(p + 1, min(len(r), p + 4))]
            end = None
            if any(v >= 0 for v in arc):
                j = p + 1
                while j < len(r) and mtop[r[j]] < 0:
                    j += 1
                while j < len(r) and mtop[r[j]] >= 0:
                    j += 1
                end = x[r[j]] if j < len(r) else None
            out.append(f"p{p} x{x[i]} {SHORT[a[i]]}{'*' if rnd[i] else ''} held{run} " +
                       (f"arc->low@x{end}" if end else "no-arc"))
    fate = "DIED" if info[e]["max_x"] < 340 else "surv"
    print(f"{e:2d} {fate} | " + " || ".join(out))
print()
for e, p in [(8, 13), (27, 9), (8, 12), (27, 8)]:
    i = ep_rows(t, e)[p]
    qq = q[i]
    print(f"ep{e} p{p} x{x[i]} act {SHORT[a[i]]} Qmax {qq.max():.1f}  RAB-RB {qq[4] - qq[3]:.2f}  RA-R {qq[2] - qq[1]:.2f}"
          f"  best nonA {SHORT[max([k for k in range(12) if not HAS_A[k]], key=lambda k: qq[k])]}")
