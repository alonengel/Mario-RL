"""Diagnostic: how much of the late panorama is flagged 'unstable' (would hide enemies), per level-x region and row band.
Usage: python work/analysis/late/l05b_unst.py"""
import numpy as np
from latelib import late_panorama, R0

p = late_panorama()
gu = p.g_unst
L = gu.shape[1]
for xa in range(850, L - 50, 50):
    band = gu[:, xa:xa + 50]
    rows = np.flatnonzero(band.any(1)) + R0
    print(f"x {xa}-{xa+50}: unstable px {band.sum():5d}  rows {rows.min() if len(rows) else '-'}-{rows.max() if len(rows) else '-'}")
