"""Which hidden units (try1) are selective for the early ascent of the jump after pit 1 (take-off x 1140-1200, 'MID')?
For every take-off (state jump_start) in calls 0 and 1, rows k = 1..3 decisions after it (same episode, consecutive steps)
are grouped by take-off x region. Prints, per region, n and the mean activation of the units with the largest
MID mean / (max over other regions' means) ratio, and the per-row distribution in MID vs the other regions.
Usage: python work/analysis/late/l09_context_units.py"""
import numpy as np
from latelib import load, HERE

REG = [("start", 0, 200), ("G1", 200, 330), ("bricks", 330, 420), ("pipe1", 420, 480), ("pipe2", 480, 615),
       ("pipe3", 615, 740), ("pipe4", 740, 915), ("pit1", 915, 1110), ("MID", 1140, 1200), ("post", 1200, 1330),
       ("pit2", 1330, 1430), ("far", 1430, 4000)]


def ascent_rows(call):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    pos = {r: j for j, r in enumerate(c["rows"])}
    ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
    out = []  # (cache index, k, region, takeoff row)
    for i0 in np.flatnonzero(z["jump_start"]):
        x0 = xb[i0]
        reg = next((n for n, a, b in REG if a <= x0 < b), None)
        for k in (1, 2, 3):
            i = i0 + k
            if i < len(ep) and ep[i] == ep[i0] and st[i] == st[i0] + k and i in pos and z["airborne"][i]:
                out.append((pos[i], k, reg, i0))
    return c, out, tr, z


allh, allk, allreg, allx = [], [], [], []
for call in (0, 1):
    c, out, tr, z = ascent_rows(call)
    for j, k, reg, i0 in out:
        allh.append(c["h"][j])
        allk.append(k)
        allreg.append(reg)
        allx.append(tr["x_before"][i0])
H = np.array(allh)
K = np.array(allk)
R = np.array(allreg)
names = [n for n, _, _ in REG]
print("rows per region (k1-3):", {n: int((R == n).sum()) for n in names})
means = np.array([H[R == n].mean(0) if (R == n).any() else np.zeros(512) for n in names])
mid = names.index("MID")
others = [i for i in range(len(names)) if i != mid and (R == names[i]).sum() >= 5]
ratio = means[mid] / (means[others].max(0) + 1.0)
order = np.argsort(-ratio)[:15]
print("\nunits by MID mean / (max other-region mean + 1):")
print("unit  ratio | " + " ".join(f"{n:>7s}" for n in names))
for u in order:
    print(f"u{u:3d} {ratio[u]:5.2f} | " + " ".join(f"{means[i, u]:7.2f}" for i in range(len(names))))
for u in (0, 153, 429, 15, 447, 93, 273, 189, 122, 26, 399, 181):
    print(f"u{u:3d} {ratio[u]:5.2f} | " + " ".join(f"{means[i, u]:7.2f}" for i in range(len(names))))
# per-row view for the best few
print("\nper-row activations at MID (k1,k2,k3 order of rows) vs other-region percentiles (p90 / max):")
for u in list(order[:6]):
    v = H[R == "MID", u]
    oth = H[(R != "MID"), u]
    print(f"u{u}: MID rows {np.round(v, 1).tolist()} | others p90 {np.percentile(oth, 90):.1f} p99 {np.percentile(oth, 99):.1f} max {oth.max():.1f}")
