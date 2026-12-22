import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w = dict(np.load("work/trial2.npz")); W8 = w["8.weight"]
t, r = load("009"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]; pic = t["picture"]
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
mA = q[:,A].max(1) - q[:,NA].max(1)
n = len(x)
# rising right beside a wall: Mario moved up, and the cell to his right at his row or the row below is solid, and the wall continues above him
tg = np.zeros(n, bool)
for i in range(n):
    r_, c_ = L["mr"][i], L["mc"][i]
    if r_ < 2 or c_ < 0 or c_+1 > 15: continue
    if L["dr"][i] < 0 and pic[i, r_, c_+1] == 1 and pic[i, r_-1, c_+1] == 1:
        tg[i] = True
print("rising with a wall directly to the right that continues above Mario:", tg.sum(), " by x/100:", " ".join(f"{k}:{c}" for k,c in enumerate(np.bincount(x[tg]//100, minlength=33)) if c))
print("  greedy A fraction:", (mA[tg]>0).mean(), " mA quantiles:", np.round(np.quantile(mA[tg],[.1,.25,.5,.75,.9]),2), " by Mario col:", np.bincount(L["mc"][tg], minlength=10))
import edits
bs = H[:,edits.BB].sum(1)
print("  regime: silent", (tg&(bs<5)).sum(), "semi", (tg&(bs>=5)&(bs<=150)).sum(), "normal", (tg&(bs>150)).sum())
bad = tg & (mA<=0)
print("  A not preferred in", bad.sum(), "of them; actions chosen there:", np.bincount(act[bad], minlength=12))
other = ~tg
mean_t = H[tg].mean(0); frac_t = (H[tg]>1).mean(0); frac_o = (H[other]>1).mean(0)
score = frac_t - frac_o
pref = W8[A].mean(0) - W8[NA].mean(0)
print("unit | frac>1 in target, elsewhere | mean act target | A-pref | frac>1 among target with A not preferred")
for h in np.argsort(-score)[:16]:
    print(f"{h:4d} | {frac_t[h]:.2f} {frac_o[h]:.3f} | {mean_t[h]:6.2f} | {pref[h]:+.3f} | {(H[bad][:,h]>1).mean():.2f}")
