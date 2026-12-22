import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
H = t["hidden"]
BB = [426,350,338,480,79,454,508,116,180,60,63,266,90,57]
bs = H[:,BB].sum(1)
for h in (487,204,457):
    a = H[:,h]; n = bs>150
    print(h, "normal regime: frac>0.5", (a[n]>0.5).mean(), "mean", a[n].mean(), "q95", np.quantile(a[n],.95), "max", a[n].max())
print("backbone per-unit mean in normal regime:", np.round(H[bs>150][:,BB].mean(0),1), "sum", H[bs>150][:,BB].sum(1).mean())
