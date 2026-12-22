import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
w = dict(np.load("base.npz")); W8 = w["8.weight"]; b8 = w["8.bias"]
H = t["hidden"]; q = t["q"]; act = t["action"]; g = ~t["random"]
Aset = [2,4,5,7,9]; nonA = [0,1,3,6,8,10,11]
pref = W8[Aset].mean(0) - W8[nonA].mean(0)      # per unit preference for pressing A
isA = np.isin(act, Aset)
has = L["has_m"]
desc = has & (L["dr"]>0) & L["air"]          # airborne, moved down a row in the last decision
jl = has & (L["dr"]>0) & L["ground"]         # just landed
gs = has & (L["dr"]==0) & L["ground"] & ~L["same4"]
asc = has & (L["dr"]<0)
apex = has & (L["dr"]==0) & L["air"]
for name, m in (("desc-air",desc),("just-landed",jl),("ground-stable",gs),("asc",asc),("apex/flat air",apex)):
    mm = m & g
    print(f"{name:14s} n={mm.sum():5d}  greedy A-action frac={isA[mm].mean():.2f}   mean(QA-QnonA)={ (q[mm][:,Aset].max(1)-q[mm][:,nonA].max(1)).mean():.2f}")
# contributions
C = H * pref[None,:]      # (N,512) contribution of each unit to A-preference (mean-based)
print("\nunit | pref | mean contrib: desc-air  just-landed  ground-stable  asc  apex | (when A chosen in desc) ")
dA = desc & g & isA
order = np.argsort(-np.abs(C[desc|jl].mean(0)))[:45]
for h in order:
    print(f"{h:4d} | {pref[h]:+.3f} | {C[desc,h].mean():+6.2f} {C[jl,h].mean():+6.2f} {C[gs,h].mean():+6.2f} {C[asc,h].mean():+6.2f} {C[apex,h].mean():+6.2f} | {C[dA,h].mean():+6.2f}")
print("bias pref:", b8[Aset].mean()-b8[nonA].mean())
