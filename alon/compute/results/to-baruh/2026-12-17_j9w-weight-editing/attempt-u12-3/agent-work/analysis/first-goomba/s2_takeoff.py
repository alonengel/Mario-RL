"""For every episode: the A-press edges (A after a non-A decision) between x 200 and 320, Mario's air state when
pressed, and whether a high arc followed. Also: last earlier take-off and when that arc ended."""
from fg import *  # noqa

t, res, w = load_all()
z = np.load(HERE / "s2_rows.npz")
gcol, mbot = z["gcol"], z["mbot"]
ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
info = {r["episode"]: r for r in res["episodes"]}
print("ep  fate  | A-press edges in x[200,320]: pos x act(rnd) Mair_at_press -> Mair next 3 | G_col | A-held run length")
for e in range(30):
    r = ep_rows(t, e)
    R = info[e]
    fate = "DIED" if R["max_x"] < 340 else "surv"
    out = []
    for p in range(1, len(r)):
        i = r[p]
        if not (200 <= x[i] <= 320):
            continue
        if HAS_A[a[i]] and not HAS_A[a[i - 1]]:
            nxt = [mbot[r[k]] if k < len(r) else -9 for k in range(p + 1, p + 4)]
            run = 0
            k = p
            while k < len(r) and HAS_A[a[r[k]]]:
                run += 1
                k += 1
            out.append(f"pos{p} x{x[i]} {SHORT[a[i]]}{'*' if rnd[i] else ''} air@press={mbot[i] if mbot[i] >= 0 else 'low'} "
                       f"next={[v if v >= 0 else 'lo' for v in nxt]} G{gcol[i]} held{run}")
    print(f"{e:2d} {fate} start{R['start_steps']:2d} | " + " || ".join(out))
