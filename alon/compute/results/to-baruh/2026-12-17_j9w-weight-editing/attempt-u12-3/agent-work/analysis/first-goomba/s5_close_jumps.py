"""Empirical: take-off edges (A after non-A) with a Goomba 5..35 px ahead anywhere in the trace; did a real
jump follow (sky-band blob appears within 2 rows), and did the episode die within the next 10 decisions?"""
from fg import *  # noqa
from detect import mario_air

t, res, w = load_all()
dist = np.load(HERE / "s4_dist.npy")
ep, x, a, rnd = t["episode"], t["x_before"], t["action"], t["random"]
info = {r["episode"]: r for r in res["episodes"]}
rows = []
for e in range(30):
    r = ep_rows(t, e)
    for p in range(1, len(r) - 2):
        i = r[p]
        if not (HAS_A[a[i]] and not HAS_A[a[r[p - 1]]]):
            continue
        d = dist[i]
        if not (5 <= d <= 35):
            continue
        m0 = mario_air(t["picture"][i])
        m1 = mario_air(t["picture"][r[p + 1]])
        m2 = mario_air(t["picture"][r[p + 2]])
        jumped = (m0 is None) and (m2 is not None)
        died_soon = info[e]["end"] == "died" and (len(r) - 1 - p) <= 10
        rows.append((e, p, x[i], d, SHORT[a[i]] + ("*" if rnd[i] else ""), m0 is None, jumped, died_soon, len(r) - 1 - p))
print("ep pos x d act lowAtEdge jumped diedWithin10 (decisions left)")
for rr in rows:
    print("  e%d p%d x%d d%.1f %s low=%s jump=%s died10=%s left=%d" % rr)
J = [rr for rr in rows if rr[6]]
for lo, hi in [(5, 12), (12, 18), (18, 25), (25, 36)]:
    s = [rr for rr in J if lo <= rr[3] < hi]
    print(f"real jumps with Goomba d in [{lo},{hi}): n={len(s)}  died within 10 decisions: {sum(rr[7] for rr in s)}")
