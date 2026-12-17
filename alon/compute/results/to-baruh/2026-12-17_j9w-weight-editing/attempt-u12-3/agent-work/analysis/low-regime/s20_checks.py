"""Small checks for REPORT.md claims."""
import numpy as np

from lr_common import HERE, basic, regime

d = basic()
g = np.load(HERE / "geometry.npz")
low = regime(d["qmax"]) == "low"
mx = g["mx"]
x = d["x"]
print("low rows without screen-x estimate:", int(np.sum(low & np.isnan(mx))), "at x:", sorted(set(x[low & np.isnan(mx)].tolist())))
area = (x >= 400) & (x <= 1000)
print("rows in x 400..1000 without estimate:", int(np.sum(area & np.isnan(mx))), "of which low:", int(np.sum(area & np.isnan(mx) & low)))
