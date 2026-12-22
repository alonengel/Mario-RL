import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]
S = L["same4"]
FW = S & L["ground"] & L["wall_r"]           # frozen at right wall
print("frozen:", S.sum(), "frozen & wall_r & ground:", FW.sum())
print("active units per state: normal mean", (H[~S]>0).sum(1).mean(), " frozen mean", (H[S]>0).sum(1).mean())
print("sum activation: normal", H[~S].sum(1).mean(), " frozen", H[S].sum(1).mean())
# unique frozen-wall states only once
seen = {}
for i in np.flatnonzero(FW): seen.setdefault(t["picture"][i].tobytes(), i)
fi = np.array(list(seen.values()))
print("unique frozen-wall states:", len(fi))
mu_f = H[fi].mean(0); frac_f = (H[fi]>0.05).mean(0)
N = ~S
mu_n = H[N].mean(0); frac_n = (H[N]>0.05).mean(0); p99 = np.quantile(H[N], 0.99, axis=0)
score = frac_f - frac_n
order = np.argsort(-score)[:30]
print("unit  frac_frozenwall  frac_normal  mean_fw  mean_normal  p99_normal")
for h in order:
    print(f"{h:4d}   {frac_f[h]:.2f}   {frac_n[h]:.3f}   {mu_f[h]:.3f}   {mu_n[h]:.3f}   {p99[h]:.3f}")
# also dead units
print("units never active in whole trace:", np.flatnonzero((H>0).sum(0)==0))
print("units active < 0.5% of the time:", np.flatnonzero((H>0).mean(0)<0.005))
