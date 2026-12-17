"""Distribution of h367 (and h349, h463) by situation x posture, to see whether a threshold separates
'standing at a pipe base' from 'rising next to the pipe' and from the left-edge traps.
Usage: python work/analysis/stuck/s16_h367.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load  # noqa: E402

D = load(0)
H, lab, z, Q = D["H"], D["lab"], D["z"], D["Q"]
dy = z["dy"]
og, air = z["on_ground"].astype(bool), z["airborne"].astype(bool)
post = np.full(len(lab), "other", dtype=object)
post[og & (np.abs(np.nan_to_num(dy, nan=9)) <= 1)] = "stand"
post[air & (dy <= -1)] = "rise"
post[air & (dy >= 1)] = "fall"
xb = D["xb"]
base_any = ((xb >= 715) & (xb <= 724)) | ((xb >= 880) & (xb <= 900)) | ((xb >= 588) & (xb <= 595))
groups = {
    "pipe base (q<8) stand": base_any & (Q.max(1) < 8) & (post == "stand"),
    "pipe base (q<8) rise": base_any & (Q.max(1) < 8) & (post == "rise"),
    "pipe base any-q rise": base_any & (post == "rise"),
    "pipe base (q>=5) stand": base_any & (Q.max(1) >= 5) & (post == "stand"),
    "P2TOP stand": (lab == "P2TOP") & (post == "stand"),
    "P2TOP rise/fall": (lab == "P2TOP") & np.isin(post, ["rise", "fall"]),
    "EDGE812 stand": (lab == "EDGE812") & (post == "stand"),
    "GAP23 stand": (lab == "GAP23") & (post == "stand"),
    "GAP12 stand": (lab == "GAP12") & (post == "stand"),
    "APP_P2 all": lab == "APP_P2",
    "APP_P3 rise": (lab == "APP_P3") & (post == "rise"),
    "APP_P3 stand": (lab == "APP_P3") & (post == "stand"),
    "APP_P4 rise": (lab == "APP_P4") & (post == "rise"),
    "APP_P4 stand": (lab == "APP_P4") & (post == "stand"),
    "NORMAL": lab == "NORMAL",
}
for u in [367, 349, 463]:
    print(f"=== unit {u}: n, p5 p25 p50 p75 p95 max, frac>8, frac>10")
    for k, m in groups.items():
        if m.sum() == 0:
            continue
        h = H[m, u]
        print(f"  {k:26s} {m.sum():5d} " + " ".join(f"{np.percentile(h,p):5.1f}" for p in [5, 25, 50, 75, 95]) +
              f" {h.max():5.1f} | {np.mean(h>8):.2f} {np.mean(h>10):.2f}")
