import sys; sys.path.insert(0,"work")
from lib import *
t, r = load("000")
ep = t["episode"]; act = t["action"]; rnd = t["random"]; q = t["q"]
stuck = np.isin(ep, [17,19])
print("greedy action hist, non-stuck eps:", np.bincount(act[~rnd & ~stuck], minlength=12))
print("greedy action hist, ep17:", np.bincount(act[~rnd & (ep==17)], minlength=12))
print("greedy action hist, ep19:", np.bincount(act[~rnd & (ep==19)], minlength=12))
# for greedy left-action choices in non-stuck eps: best non-left action and gap
g = ~rnd & ~stuck
right = [1,2,3,4]; left=[6,7,8,9]
for a in range(12):
    m = g & (act==a)
    if m.sum()==0: continue
    qq = q[m]
    alt = qq.copy(); alt[:, a] = -1e9
    second = alt.argmax(1)
    gap = qq[np.arange(len(qq)), a] - alt.max(1)
    print(f"action {a:2d} {ACT[a]:6s} n={m.sum():4d} gap median {np.median(gap):.2f} mean {gap.mean():.2f}  runner-up hist {np.bincount(second, minlength=12)}")
# mean Q spread
sp = np.sort(q[g],axis=1)
print("median top1-top2:", np.median(sp[:,-1]-sp[:,-2]), " median top1-median:", np.median(sp[:,-1]-sp[:,6]), "median top1-min:", np.median(sp[:,-1]-sp[:,0]))
print("mean q:", q[g].mean(0))
print("mean (q - rowmean):", (q[g]-q[g].mean(1,keepdims=True)).mean(0))
