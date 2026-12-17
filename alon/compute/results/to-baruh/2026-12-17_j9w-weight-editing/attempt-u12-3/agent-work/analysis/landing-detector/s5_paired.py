"""Within-jump paired contrasts of the conv features (controls for place / scene). Statistics only.
For every jump at the scroll column (SC) that takes off from and lands on the ground level (feet 68-74):
  pair P1: LAND row  vs  the first ascent row (UP k=1) of the same jump   (newest feet ~66 vs ~68; opposite motion)
  pair P2: FG row    vs  the last settled ground row before take-off (G3+ or G2, the press row) (both newest at 72)
  pair P3: FG row    vs  UP k=2 row of the same jump
Sign consistency = fraction of jumps where feature(target row) > feature(reference row) (ties count 1/2)."""
import numpy as np
from ld_common import load, categories, positions, levels, fname, HERE

d = load(hidden=False)
C = categories(d)
P = positions(d)
F = d["F"].astype(np.float32)
ph, ep, uk, gk = d["ph"], d["ep"], d["uk"], d["gk"]
land, fg = d["land"], d["fg"]
lvl = d["lvl"]
n = len(ph)
jumps = []
i = 0
while i < n:
    if ph[i] == 1 and uk[i] == 1:
        # walk forward through UP then DOWN to LAND and FG
        j = i
        while j + 1 < n and ep[j + 1] == ep[i] and ph[j + 1] == 1:
            j += 1
        k = j
        while k + 1 < n and ep[k + 1] == ep[i] and ph[k + 1] == 2:
            k += 1
        if k > j and land[k] and k + 1 < n and fg[k + 1] and ep[k + 1] == ep[i]:
            pre = i - 1 if (i - 1 >= 0 and ep[i - 1] == ep[i] and ph[i - 1] == 0) else -1
            up2 = i + 1 if (i + 1 <= j) else -1
            jumps.append((i, up2, j, k, k + 1, pre))
        i = j + 1
    else:
        i += 1
jumps = np.array(jumps)
print("jumps with take-off and landing found:", len(jumps))
sc = P["SC"]
gnd = (lvl >= 68) & (lvl <= 74)
sel = np.array([sc[a] and sc[lnd] and gnd[lnd] and gnd[a] for a, _, _, lnd, _, _ in jumps])
J = jumps[sel]
print("SC ground-to-ground jumps:", len(J), " with UP k=2:", int((J[:, 1] >= 0).sum()), " with pre-ground row:",
      int((J[:, 5] >= 0).sum()))
lines = [f"SC ground-to-ground jumps: {len(J)}"]


def consist(a, b):
    diff = F[a] - F[b]
    return ((diff > 0).sum(0) + 0.5 * (diff == 0).sum(0)) / len(a), np.median(diff, 0)


res = {}
res["P1 LAND-UP1"] = consist(J[:, 3], J[:, 0])
m2 = J[:, 5] >= 0
res["P2 FG-preG"] = consist(J[m2, 4], J[m2, 5])
m3 = J[:, 1] >= 0
res["P3 FG-UP2"] = consist(J[m3, 4], J[m3, 1])
res["P4 LAND-preG"] = consist(J[m2, 3], J[m2, 5])
for k, (cs, md) in res.items():
    o = np.argsort(-cs)[:12]
    ol = np.argsort(cs)[:8]
    s = f"\n{k}: features with highest consistency (target > ref): " + " ".join(
        f"{fname(j)}:{cs[j]:.2f}/{md[j]:+.2f}" for j in o)
    s += f"\n{k}: lowest (target < ref): " + " ".join(f"{fname(j)}:{cs[j]:.2f}/{md[j]:+.2f}" for j in ol)
    print(s)
    lines.append(s)
# joint: target higher than both references in P1 and P2
c1, c2, c3 = res["P1 LAND-UP1"][0], res["P2 FG-preG"][0], res["P3 FG-UP2"][0]
c4 = res["P4 LAND-preG"][0]
j_land = np.minimum(c1, c4)
j_fg = np.minimum(c2, c3)
for nm, v in (("LAND (min of P1,P4)", j_land), ("FG (min of P2,P3)", j_fg)):
    o = np.argsort(-v)[:15]
    s = f"\n{nm} higher: " + " ".join(f"{fname(j)}:{v[j]:.2f}" for j in o)
    o = np.argsort(np.maximum(c1, c4) if nm.startswith("LAND") else np.maximum(c2, c3))[:15]
    vv = np.maximum(c1, c4) if nm.startswith("LAND") else np.maximum(c2, c3)
    s += f"\n{nm} lower: " + " ".join(f"{fname(j)}:{vv[j]:.2f}" for j in o)
    print(s)
    lines.append(s)
# per-channel: how many cells with consistency >= 0.8 or <= 0.2
for nm, v in (("P1", c1), ("P2", c2), ("P3", c3), ("P4", c4)):
    hi = (v.reshape(64, 49) >= 0.8).sum(1)
    lo = (v.reshape(64, 49) <= 0.2).sum(1)
    o = np.argsort(-(hi + lo))[:12]
    s = f"\n{nm} channels with most strongly consistent cells (>=0.8 / <=0.2): " + " ".join(
        f"c{c}:{hi[c]}/{lo[c]}" for c in o)
    print(s)
    lines.append(s)
np.savez(HERE / "s5_paired.npz", J=J, c1=c1, c2=c2, c3=c3, c4=c4)
(HERE / "s5_paired.txt").write_text("\n".join(lines), encoding="utf-8")
