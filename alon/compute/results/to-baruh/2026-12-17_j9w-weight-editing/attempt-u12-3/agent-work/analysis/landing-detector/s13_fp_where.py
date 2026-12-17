"""Where do the hand sets S1 (c24(4,2)) and D1 (direction group) fire on must-not-fire rows?  Per regime and x-zone.
Statistics only."""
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
sc = P["SC"]
base = sc & L["GND"]
reg = d["reg"]
x = d["x"]
SETS = {"S1": ["c24(4,2)"], "D1": ["c54(3,2)", "c15(3,2)", "c15(2,2)", "c54(2,2)", "c26(2,3)"]}
zones = [(0, 400, "x<400"), (400, 560, "400-560"), (560, 650, "pipe2 560-650"), (650, 780, "pipe3 650-780"),
         (780, 940, "pipe4 780-940"), (940, 5000, "x>=940")]
for name, specs in SETS.items():
    v = np.zeros(len(x))
    for s in specs:
        j = fidx(s)
        xx = F[:, j].astype(np.float64)
        v += xx / xx[sc].std()
    th = np.percentile(v[(C["UP1-4"] | C["G3+"]) & base], 90)
    print(f"\n== {name} (threshold p90 = {th:.2f})")
    for cat in ["LAND", "FG", "UP1-4", "G3+"]:
        for rg in (0, 1, 2):
            m = C[cat] & base & (reg == rg)
            if m.sum() == 0:
                continue
            print(f"  {cat:6s} reg {'LMH'[rg]} n={m.sum():4d} median {np.median(v[m]):6.2f} fire {(v[m] > th).mean():.2f} | " +
                  " ".join(f"{zn}:{(v[m & (x >= a) & (x < b)] > th).sum()}/{(m & (x >= a) & (x < b)).sum()}"
                           for a, b, zn in zones if (m & (x >= a) & (x < b)).sum()))
