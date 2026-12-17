"""Summary statistics of the final locator for the report."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
lab = np.load(OUT / "labels.npz")
z = np.load(OUT / "pano.npz")
conf, f, top, m = L["conf"], L["y"], L["top"], L["m"]
ph = lab["phase"]
print("pictures", len(conf))
print("conf<2:", int((conf < 2).sum()), " conf<3:", int((conf < 3).sum()), " conf<5:", int((conf < 5).sum()))
print("feet>=80 (below ground, pit):", int((f >= 80).sum()))
print("height feet-top+1 percentiles 5/50/95:", np.percentile(f - top + 1, [5, 50, 95]))
print("screen x m: percentiles 1/5/50/95/99", np.percentile(m, [1, 5, 50, 95, 99]), " frames with m<=2:", int((m <= 2).sum()))
print("feet row of GROUND rows:", {int(k): int(v) for k, v in zip(*np.unique(f[ph == 0], return_counts=True)) if v >= 30})
print("registration cost percentiles 50/90/99/max:", np.percentile(z["regcost"], [50, 90, 99, 100]).round(2))
