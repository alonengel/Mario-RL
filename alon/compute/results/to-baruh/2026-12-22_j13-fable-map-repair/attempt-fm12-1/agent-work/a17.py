import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
F = np.load("work/F000.npy")
S, valid = stacks(t)
n = len(F)
# previous-frame Mario row from the stack (frame index 2), newest = frame 3
def mpos(p):
    rc = np.argwhere(p==3)
    return (int(rc[-1][0]), int(rc[-1][1])) if len(rc) else None
G = np.zeros((n,64), np.float32); cls = np.full(n, -1)
for i in range(n):
    if not valid[i]: continue
    a = mpos(S[i,3]); b = mpos(S[i,2])
    if a is None or b is None: continue
    r_, c_ = a
    ii = [k for k in range(7) if abs(2*k-r_)<=1]; jj = [k for k in range(8) if abs(2*k-c_)<=1]
    G[i] = F[i][:, ii][:, :, jj].sum(axis=(1,2))
    cls[i] = 0 if b[0] < a[0] else (1 if b[0] > a[0] else 2)   # 0 desc, 1 asc, 2 same row
for name, c in (("desc",0),("asc",1),("same",2)): print(name, (cls==c).sum())
print("ch | mean: desc asc same | frac>0.3: desc asc same | q10 desc, q90 asc, q90 same")
sel = []
for k in range(64):
    d, a, s = G[cls==0,k], G[cls==1,k], G[cls==2,k]
    sel.append((k, d.mean(), a.mean(), s.mean(), (d>0.3).mean(), (a>0.3).mean(), (s>0.3).mean(), np.quantile(d,0.1), np.quantile(a,0.9), np.quantile(s,0.9)))
for z in sorted(sel, key=lambda z: -(z[4]-max(z[5],z[6]))):
    print(f"{z[0]:2d} | {z[1]:6.2f} {z[2]:6.2f} {z[3]:6.2f} | {z[4]:.2f} {z[5]:.2f} {z[6]:.2f} | {z[7]:6.2f} {z[8]:6.2f} {z[9]:6.2f}")
np.save("work/G000.npy", G); np.save("work/cls000.npy", cls)
