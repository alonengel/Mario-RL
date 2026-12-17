"""For one conv feature (or a +/- list of features), percentiles per category and condition, firing fractions at
thresholds read off the must-not-fire distribution, and the top-valued must-not-fire rows (for montages).
usage: python s8_feature_rows.py c24(4,2) [c63(4,2)- ...]   (suffix '-' = subtract; each feature divided by its SC p90)"""
import sys
import numpy as np
from ld_common import load, categories, positions, levels, HERE


def fidx(s):
    c = int(s[1:s.index("(")])
    r, k = map(int, s[s.index("(") + 1:s.index(")")].split(","))
    return c * 49 + r * 7 + k


d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
F = d["F"]
specs = sys.argv[1:]
v = np.zeros(len(d["R"]))
for s in specs:
    sign = -1.0 if s.endswith("-") else 1.0
    j = fidx(s.rstrip("-"))
    x = F[:, j].astype(np.float64)
    scale = np.percentile(x[P["SC"]], 90) + 1e-6
    v += sign * x / scale
    print(f"{s}: index {j}, SC p90 scale {scale:.3f}")
uk = d["uk"]
cats = {"LAND": C["LAND"], "FG": C["FG"], "G2": C["G2"], "DOWNmid": C["DOWNmid"],
        "UP1": C["UP1-4"] & (uk == 1), "UP2": C["UP1-4"] & (uk == 2), "UP3": C["UP1-4"] & (uk == 3),
        "UP4": C["UP1-4"] & (uk == 4), "UP5+": C["UP5+"], "G3+": C["G3+"]}
for pn, ln in [("SC", "GND"), ("SC", "ELEV"), ("LEFT", "GND"), ("EDGE", "ELEV"), ("EDGE", "GND")]:
    base = P[pn] & L[ln]
    print(f"\n== {pn}-{ln}")
    for k, m in cats.items():
        s = v[m & base]
        if len(s) == 0:
            continue
        print(f"  {k:8s} n={len(s):5d}  p10 {np.percentile(s, 10):6.2f} p50 {np.percentile(s, 50):6.2f} "
              f"p90 {np.percentile(s, 90):6.2f} p97 {np.percentile(s, 97):6.2f} max {s.max():6.2f}")
    nf = (C["UP1-4"] | C["G3+"]) & base
    if nf.sum() > 20:
        for q in (90, 95, 99):
            th = np.percentile(v[nf], q)
            print(f"   threshold = p{q} of UP1-4+G3+ ({th:.2f}): fires in " + " ".join(
                f"{k}:{(v[m & base] > th).mean():.2f}" for k, m in cats.items() if (m & base).sum()))
# top must-not-fire rows at SC-GND
base = P["SC"] & L["GND"]
for k in ["G3+", "UP1", "UP2", "UP3", "UP4"]:
    idx = np.flatnonzero(cats[k] & base)
    o = idx[np.argsort(-v[idx])[:10]]
    print(f"\n top {k} rows (SC-GND): " + " ".join(f"e{d['ep'][i]}:{d['pos'][i]}:x{d['x'][i]}:{v[i]:.2f}" for i in o))
idx = np.flatnonzero(cats["LAND"] & base)
o = idx[np.argsort(v[idx])[:10]]
print("\n lowest LAND rows (SC-GND): " + " ".join(f"e{d['ep'][i]}:{d['pos'][i]}:x{d['x'][i]}:{v[i]:.2f}" for i in o))
