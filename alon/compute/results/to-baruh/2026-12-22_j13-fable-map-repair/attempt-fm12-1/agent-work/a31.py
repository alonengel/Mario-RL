import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
w0 = dict(np.load("base.npz")); W8 = w0["8.weight"]
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; g = ~t["random"]; x = t["x_before"]; ep = t["episode"]
h = 438
print("W8[:,438] =", " ".join(f"{ACT[a]}:{W8[a,h]:+.3f}" for a in range(12)))
a = H[:,h]
on = a > 0.1
print("active states:", on.sum(), " by x/100:", " ".join(f"{i}:{c}" for i,c in enumerate(np.bincount(x[on]//100, minlength=33)) if c))
print("activation quantiles when on:", np.round(np.quantile(a[on],[.1,.5,.9,1]),2))
print("actions taken (greedy) when on:", np.bincount(act[on&g], minlength=12))
# pit 2 approach rows
print("\npit-2 approach, per episode: x: act  h438  Q[L+B]-Q[R+B]  (ground states x 1280..1350)")
for e in range(30):
    idx = np.flatnonzero((ep==e)&(x>=1280)&(x<=1352))
    if len(idx)==0: continue
    print(f"ep{e:2d} {r['episodes'][e]['max_x']:4d}: " + "  ".join(f"{x[i]}:{ACT[act[i]]}{'*' if t['random'][i] else ''} h={a[i]:.1f} d={q[i,8]-q[i,3]:+.2f}" for i in idx))
