"""Margins along death sequences: Q[chosen] - Q[no-A twin], Q[chosen]-Q[RB], and candidate unit values."""
from fg import *  # noqa

t, res, w = load_all()
dist = np.load(HERE / "s4_dist.npy")
ep, x, a, q, rnd = t["episode"], t["x_before"], t["action"], t["q"], t["random"]
H = t["hidden"].astype(np.float64)
TWIN = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}
U = [122, 432, 139, 15, 228, 129, 463]
# hand-labelled from montages/pixel dumps: first decision that STARTS with Mario standing after the in-air press
GROUND_FROM = {0: 21, 7: 25, 8: 21, 11: 25, 16: 24, 27: 17, 29: 22}
START = {0: 18, 7: 23, 8: 17, 11: 22, 16: 21, 27: 13, 29: 15}
print("pos x act | Q[a]-Q[twin] Q[a]-Q[RB] Qmax | dist | units", U)
for e in DEATHS:
    r = ep_rows(t, e)
    print(f"--- ep {e} (ground from pos {GROUND_FROM[e]})")
    for p in range(START[e], len(r)):
        i = r[p]
        ai = a[i]
        tw = TWIN.get(ai, ai)
        print(f"p{p:3d} x{x[i]:4d} {SHORT[ai]:4s}{'*' if rnd[i] else ' '} {'G' if p >= GROUND_FROM[e] else 'air'} | "
              f"{q[i, ai] - q[i, tw]:6.2f} {q[i, ai] - q[i, 3]:6.2f} {q[i].max():6.1f} | d{dist[i]:5.1f} | "
              + " ".join(f"{H[i, u]:5.1f}" for u in U))
