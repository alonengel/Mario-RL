"""Unit 10 (relu(pre139 - 12)) under larger scene shifts: which rows fire, and is it an edge artifact?
For the probe rows of c05 in GAP34/P4/G1/MID/BEYOND, recompute pre139 for scene shifts s = +1..+4 columns with three
fillings of the s new left columns: edge repeat (as in c05), sky (137), and the original columns (content kept in place,
i.e. only the rest moves). Also shifts to the left (new right columns).
Usage: python work/analysis/critic/c07_u10_shift.py"""
import numpy as np

from crlib import HERE, load, nets, obs_for, features, ZNAMES, shift_cols

w = nets()["try2"]
W139 = w["7.weight"][139].astype(np.float64)
b139 = float(w["7.bias"][139])
D = {c: load(c) for c in (0, 1, 2, 3)}


def pre139(obs):
    return features(w, obs).astype(np.float64) @ W139 + b139


rows = []
for c, d in D.items():
    m = np.isin(d["zone"], [ZNAMES.index(z) for z in ("G1", "GAP34", "P4", "PIT1RUN", "MID", "BEYOND")])
    p = d["pre2"][:, 139]
    idx = np.flatnonzero(m & (p > -2))
    rng = np.random.default_rng(c)
    if len(idx) > 400:
        idx = np.sort(rng.choice(idx, 400, replace=False))
    for i in idx:
        rows.append((c, i))
obs = np.stack([obs_for(D[c]["tr"], D[c]["rows"][i:i + 1])[0] for c, i in rows])
zone = np.array([D[c]["zone"][i] for c, i in rows])
p0 = pre139(obs)
print(f"rows {len(rows)}")


def fill_variant(o, s, mode):
    out = shift_cols(o, s, keep_rows=12)
    if s > 0:
        k = int(np.ceil(s))
        if mode == "sky":
            out[..., 12:, :k] = 137
        elif mode == "orig":
            out[..., 12:, :k] = o[..., 12:, :k]
    elif s < 0:
        k = int(np.ceil(-s))
        if mode == "sky":
            out[..., 12:, 84 - k:] = 137
        elif mode == "orig":
            out[..., 12:, 84 - k:] = o[..., 12:, 84 - k:]
    return out


for s in (1, 2, 3, 4, -1, -2, -4):
    for mode in ("edge", "sky", "orig"):
        p = pre139(fill_variant(obs, s, mode))
        line = f"shift {s:+d} fill {mode:4s}: rows with pre139 > 12: {(p > 12).sum():4d}; by zone: "
        for zn in ("G1", "GAP34", "P4", "PIT1RUN", "MID", "BEYOND"):
            mz = zone == ZNAMES.index(zn)
            line += f"{zn} {(p[mz] > 12).sum()}/{mz.sum()} (max {p[mz].max():5.1f})  "
        print(line)
print("unshifted: " + "  ".join(f"{zn} max {p0[zone == ZNAMES.index(zn)].max():5.1f}"
                                for zn in ("G1", "GAP34", "P4", "PIT1RUN", "MID", "BEYOND")))
