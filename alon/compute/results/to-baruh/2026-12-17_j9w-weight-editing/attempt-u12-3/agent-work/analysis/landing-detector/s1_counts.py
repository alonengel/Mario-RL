"""Counts of the target / must-not-fire sets by screen position, support level and regime (call 000)."""
import numpy as np
from ld_common import load, categories, positions, levels, NAMES, HAS_A

d = load(features=False, hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
reg = d["reg"]
RN = ["LOW", "MID", "HIGH"]
print("rebuilt rows", len(d["R"]))
print("category totals:", {k: int(v.sum()) for k, v in C.items()})
print("\nposition totals:", {k: int(v.sum()) for k, v in P.items()})
for cn in ["LAND", "FG", "G2", "G3+", "UP1-4", "UP5+", "DOWNmid"]:
    s = C[cn]
    line = f"{cn:8s}"
    for pn, pm in P.items():
        for ln, lm in L.items():
            line += f" {pn}-{ln}:{int((s & pm & lm).sum()):5d}"
        line += f" {pn}-nolvl:{int((s & pm & np.isnan(d['lvl'])).sum()):4d} |"
    print(line)
print("\nby regime (LOW/MID/HIGH) for SC position:")
for cn in ["LAND", "FG", "G2", "G3+", "UP1-4", "UP5+", "DOWNmid"]:
    s = C[cn] & P["SC"]
    print(f"  {cn:8s}", " ".join(f"{RN[r]}:{int((s & (reg == r)).sum()):5d}" for r in range(3)),
          "| GND", " ".join(f"{RN[r]}:{int((s & (reg == r) & L['GND']).sum()):4d}" for r in range(3)),
          "| ELEV", " ".join(f"{RN[r]}:{int((s & (reg == r) & L['ELEV']).sum()):4d}" for r in range(3)))
print("\nby regime for EDGE position:")
for cn in ["LAND", "FG", "G2", "G3+", "UP1-4", "UP5+", "DOWNmid"]:
    s = C[cn] & P["EDGE"]
    print(f"  {cn:8s}", " ".join(f"{RN[r]}:{int((s & (reg == r)).sum()):5d}" for r in range(3)))
# x and m of target rows in SC
for cn in ["LAND", "FG"]:
    s = np.flatnonzero(C[cn] & P["SC"])
    print(f"\n{cn} SC rows: x percentiles", np.percentile(d["x"][s], [0, 10, 25, 50, 75, 90, 100]).astype(int),
          " m pct", np.percentile(d["m"][s], [0, 10, 50, 90, 100]).astype(int))
    xs = d["x"][s]
    hist, edges = np.histogram(xs, bins=np.arange(0, 2000, 100))
    print("   x histogram (100 px bins):", " ".join(f"{int(edges[i])}:{hist[i]}" for i in range(len(hist)) if hist[i]))
    lv = d["lvl"][s]
    print("   level values:", dict(zip(*[a.tolist() for a in np.unique(lv, return_counts=True)])))
    print("   A-held at this decision:", int(HAS_A[d["act"][s]].sum()), "of", len(s),
          "; A in previous decision:", int(HAS_A[np.maximum(d['prev'][s], 0)].sum()))
# feet trajectories over the stack for target rows (pictures i-3..i), SC GND
print("\nfeet rows of the 4 stacked pictures (i-3, i-2, i-1, i), median [p10, p90]:")
ff = d["feet_full"]
R = d["R"]
for cn in ["LAND", "FG", "G2", "G3+", "UP1-4", "DOWNmid"]:
    for ln in ["GND", "ELEV"]:
        s = np.flatnonzero(C[cn] & P["SC"] & L[ln])
        if len(s) == 0:
            continue
        st = np.stack([ff[R[s] - 3 + k] for k in range(4)], 1)
        med = np.median(st, 0)
        p10 = np.percentile(st, 10, 0)
        p90 = np.percentile(st, 90, 0)
        print(f"  {cn:8s} {ln:4s} n={len(s):4d}  " + "  ".join(f"{med[k]:.0f}[{p10[k]:.0f},{p90[k]:.0f}]" for k in range(4)))
for cn in ["UP1-4"]:
    for u in range(1, 5):
        s = np.flatnonzero(C[cn] & P["SC"] & L["GND"] & (d["uk"] == u))
        st = np.stack([ff[R[s] - 3 + k] for k in range(4)], 1)
        print(f"  UP k={u} GND n={len(s):4d} median feet", np.median(st, 0))
