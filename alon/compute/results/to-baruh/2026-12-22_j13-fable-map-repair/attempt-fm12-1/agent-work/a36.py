import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w0 = dict(np.load("base.npz")); W8 = w0["8.weight"]
t, r = load("003"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; st = t["step"]
A = [2,4,5,7,9]; NA = [0,1,3,6,8,10,11]
tg = np.zeros(len(x), bool)
for e, s in ((20,56),(29,42)):
    tg |= (ep==e)&(st==s)
print("targets:", [(int(ep[i]), int(st[i]), int(x[i])) for i in np.flatnonzero(tg)])
order = specific(H, tg, top=14, label="[falling at row 9 before first Goomba]")
pref = W8[A].mean(0) - W8[NA].mean(0)
C = H*pref[None,:]
print("A-preference (mean A weights - mean non-A weights) of these units, and their contribution in the targets:")
for h in order: print(f"  {h:4d}: pref {pref[h]:+.3f}  contributions {np.round(C[tg][:,h],2)}")
print("largest positive contributions to A-preference in targets:")
cm = C[tg].mean(0)
for h in np.argsort(-cm)[:12]:
    other = ~tg
    print(f"  {h:4d}: pref {pref[h]:+.3f} act {np.round(H[tg][:,h],1)} contrib {cm[h]:+.2f} | elsewhere frac>half-min {(H[other][:,h] > 0.5*H[tg][:,h].min()).mean():.3f}")
