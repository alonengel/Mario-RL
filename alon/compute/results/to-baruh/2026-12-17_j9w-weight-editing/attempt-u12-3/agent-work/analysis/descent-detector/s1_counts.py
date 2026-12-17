"""Counts of rebuilt call-000 rows by phase x screen-x band x feet-row band, HIGH/LOW regime (Qmax > 20)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import load_trace  # noqa: E402

t, _ = load_trace(0)
z = np.load(ROOT / "work/cache/feat_000.npz")
rows = z["rows"]
lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
ph = lab["phase"][rows]
land = lab["land"][rows]
y = loc["y"][rows]
m = loc["m"][rows]
qmax = t["q"][rows].max(1)
print("rebuilt rows", len(rows), "phase counts", np.bincount(ph, minlength=5), "LAND", land.sum())
# screen x bands
for lo, hi in ((0, 1), (1, 60), (60, 100), (100, 108), (108, 112), (112, 118), (118, 126), (126, 200)):
    mm = (m >= lo) & (m < hi)
    print(f"m [{lo:3d},{hi:3d}) n={mm.sum():5d}  G {((ph==0)&mm).sum():5d} U {((ph==1)&mm).sum():5d} "
          f"D {((ph==2)&mm).sum():5d} LAND {(land&mm).sum():4d} | HIGH {((qmax>20)&mm).sum():5d}")
near = (m >= 100) & (m <= 125)
print("\nnear-scroll rows (m 100..125):", near.sum())
bands = [(16, 24), (24, 32), (32, 40), (40, 48), (48, 56), (56, 64), (64, 72), (72, 90)]
for lo, hi in bands:
    b = near & (y >= lo) & (y < hi)
    print(f" feet y [{lo},{hi}) n={b.sum():5d}  G {((ph==0)&b).sum():4d} U {((ph==1)&b).sum():4d} D {((ph==2)&b).sum():4d} "
          f"LAND {(land&b).sum():3d}  HIGH {((qmax>20)&b).sum():4d}  | HIGH G/U/D "
          f"{((ph==0)&b&(qmax>20)).sum()}/{((ph==1)&b&(qmax>20)).sum()}/{((ph==2)&b&(qmax>20)).sum()}")
print("\nfeet-row histogram of GROUND rows near scroll:", {int(k): int(v) for k, v in zip(*np.unique(y[near & (ph == 0)], return_counts=True))})
print("all rows (any m):")
for lo, hi in bands:
    b = (y >= lo) & (y < hi)
    print(f" feet y [{lo},{hi}) n={b.sum():5d}  G {((ph==0)&b).sum():4d} U {((ph==1)&b).sum():4d} D {((ph==2)&b).sum():4d} "
          f"LAND {(land&b).sum():3d}  HIGH {((qmax>20)&b).sum():4d}")
