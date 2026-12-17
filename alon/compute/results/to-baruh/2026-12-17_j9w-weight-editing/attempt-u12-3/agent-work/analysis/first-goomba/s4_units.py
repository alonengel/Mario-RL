"""Step 4: which hidden units track 'Goomba approaching on the ground ahead of Mario'?
dist = Goomba foot column - Mario's estimated left column (picture px; 1 px ~ 3 screen px)."""
from fg import *  # noqa

t, res, w = load_all()
d = np.load(HERE / "s4_det.npz")
gnear, mtop = d["gnear"], d["mtop"]
ep, x, a, q = t["episode"], t["x_before"], t["action"], t["q"]
H = t["hidden"].astype(np.float64)
W9 = w["9.weight"].astype(np.float64)
N = len(ep)
# Mario's screen column from the scroll estimate (screen never scrolls back)
mcol = np.zeros(N)
for e in range(30):
    r = ep_rows(t, e)
    scroll = np.maximum.accumulate(np.maximum(x[r] - 111, 0))
    mcol[r] = (x[r] - scroll) * 84 / 256
dist = np.where(gnear >= 0, gnear - mcol, np.nan)
np.save(HERE / "s4_dist.npy", dist)
qmax = q.max(1)
alive = np.flatnonzero((H > 0).any(0))

region = (x >= 150) & (x <= 420)
air = mtop >= 0
sets = {
    "noG": region & np.isnan(dist),
    "G>40": region & (dist > 40),
    "G30-40": region & (dist > 30) & (dist <= 40),
    "G20-30": region & (dist > 20) & (dist <= 30),
    "G10-20": region & (dist > 10) & (dist <= 20),
    "G0-10": region & (dist >= 0) & (dist <= 10),
}
print("first-Goomba region x150-420; rows per set (all / Mario low / Mario high-air):")
for k, s in sets.items():
    print(f"  {k:7s} {s.sum():4d} {np.sum(s & ~air):4d} {np.sum(s & air):4d}")

# correlation of activation with closeness (-dist) for rows with a Goomba, Mario low (ground band)
def corr(u, s):
    v, dd = H[s, u], -dist[s]
    if v.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(v, dd)[0, 1])

sg_low = region & ~np.isnan(dist) & ~air
sg_air = region & ~np.isnan(dist) & air
# other Goomba encounters (different scenery): x 500-1000 and > 1000, rows with Goomba within 30 cols ahead
other_near = (x > 450) & (dist > 0) & (dist <= 25)
other_far = (x > 450) & np.isnan(dist) & (qmax > 50)
rows = []
for u in alive:
    rows.append((u, corr(u, sg_low), corr(u, sg_air)))
rows.sort(key=lambda r: -r[1])
print("\nunit | corr(act, closeness) low / air | mean act by set (low rows):", " ".join(f"{k:>7s}" for k in sets),
      "| other-level: near-G vs no-G(Qmax>50) | W9 centered: R RA RB RAB")
for u, cl, ca in rows:
    if abs(cl) < 0.25 and abs(ca) < 0.25:
        continue
    means = [H[s & ~air, u].mean() if np.any(s & ~air) else np.nan for s in sets.values()]
    col = W9[:, u] - W9[:, u].mean()
    print(f"{u:4d} | {cl:+.2f} {ca:+.2f} | " + " ".join(f"{m:7.2f}" for m in means)
          + f" | {H[other_near, u].mean():6.2f} {H[other_far, u].mean():6.2f} | "
          + " ".join(f"{col[k]:+.2f}" for k in (1, 2, 3, 4)))
print("\nrows other_near:", other_near.sum(), "other_far:", other_far.sum())
