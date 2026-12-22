import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w = dict(np.load("work/try5.npz")); W8 = w["8.weight"]
t, r = load("005"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]; pic = t["picture"]
m = (ep==10)&(x>=2200)&(x<=2230)&(L["mc"]==5)
print("ep10 valley states (col 5):", m.sum())
# group by (row, dr sign)
from collections import defaultdict
groups = defaultdict(list)
for i in np.flatnonzero(m): groups[(int(L["mr"][i]), int(np.sign(L["dr"][i])), bool(L["ground"][i]))].append(i)
print("row dr ground | n | greedy action hist | mean Q rel: " + " ".join(ACT))
for k in sorted(groups):
    ii = np.array(groups[k]); qq = q[ii]; rel = (qq - qq.max(1, keepdims=True)).mean(0)
    print(f"{k} | {len(ii):3d} | {np.bincount(qq.argmax(1), minlength=12)} | " + " ".join(f"{v:+.2f}" for v in rel))
i0 = groups[(8,-1,False)][0] if (8,-1,False) in groups else None
if i0 is not None:
    print(show_seq([pic[i0-1], pic[i0], pic[i0+1], pic[i0+2]]))
