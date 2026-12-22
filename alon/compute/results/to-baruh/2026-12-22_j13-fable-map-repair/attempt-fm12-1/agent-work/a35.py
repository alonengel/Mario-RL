import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w0 = dict(np.load("base.npz")); W8 = w0["8.weight"]
t, r = load("003"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]
first = np.zeros(len(x), bool)
for e in range(30):
    mx = -1
    for i in np.flatnonzero(ep==e):
        if x[i] > mx: first[i] = True; mx = x[i]
fatal = first & (L["mr"]==8) & (x>=566) & (x<=578) & (q.argmax(1)==7)
order = specific(H, fatal, label="[pipe-2 jump, row 8, L+A]")
print("W8 rows L+A(7), R(1), noop(0), R+A(2), R+A+B(4) for these units:")
for h in order: print(f"  {h:4d}: L+A {W8[7,h]:+.3f}  R {W8[1,h]:+.3f}  noop {W8[0,h]:+.3f}  R+A {W8[2,h]:+.3f}  R+A+B {W8[4,h]:+.3f}")
