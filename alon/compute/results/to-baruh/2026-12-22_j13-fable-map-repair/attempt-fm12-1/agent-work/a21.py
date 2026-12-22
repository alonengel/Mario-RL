import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
w = dict(np.load("base.npz")); W8 = w["8.weight"]; b8 = w["8.bias"]
H = t["hidden"]; q = t["q"]
BB = [426,350,338,480,79,454,508,116,180,60,63,266,90,57]
bs = H[:,BB].sum(1); nact = (H>0.01).sum(1)
silent = (nact <= 6) & (bs < 5)
print("silent states:", silent.sum(), " frozen among them:", (silent&L["same4"]).sum())
print("8.bias:", np.round(b8,3))
for h in (487,204,457,138,327,106,130,85,227):
    print(f"W8[:,{h}] =", np.round(W8[:,h],3))
# which units are active in silent states, how often
cnt = (H[silent]>0.01).sum(0); order = np.argsort(-cnt)[:12]
print("units active in silent states (count, mean when active):", [(int(h), int(cnt[h]), round(float(H[silent][:,h][H[silent][:,h]>0.01].mean()),2)) for h in order])
# unit 487 in silent states by class
fz = L["same4"]
for name, m in (("frozen ground wall_r", fz&L["ground"]&L["wall_r"]), ("frozen ground no wall_r", fz&L["ground"]&~L["wall_r"]), ("frozen air", fz&L["air"]),
                ("nonfrozen ground dx<0", ~fz&L["ground"]&(L["dx"]<0)), ("nonfrozen ground dx==0", ~fz&L["ground"]&(L["dx"]==0)), ("nonfrozen ground dx>0", ~fz&L["ground"]&(L["dx"]>0)),
                ("nonfrozen air asc", ~fz&(L["dr"]<0)), ("nonfrozen air desc", ~fz&(L["dr"]>0)&L["air"]), ("nonfrozen air same", ~fz&(L["dr"]==0)&L["air"])):
    mm = silent & m & L["has_m"]
    if mm.sum()==0: continue
    # unique pictures
    a = H[mm][:,487]
    print(f"{name:26s} n={mm.sum():5d} | 487: frac>1 {np.mean(a>1):.2f} q10 {np.quantile(a,.1):5.1f} med {np.median(a):5.1f} q90 {np.quantile(a,.9):5.1f} | 204 med {np.median(H[mm][:,204]):4.1f} | 457 med {np.median(H[mm][:,457]):4.1f}")
