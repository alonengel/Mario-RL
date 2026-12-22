import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
w0 = dict(np.load("base.npz")); W8 = w0["8.weight"]; b8 = w0["8.bias"]
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; g = ~t["random"]; x = t["x_before"]; ep = t["episode"]
# states: rising toward pipe 2: x 556..590, Mario row 8 or 9, in air
print("          " + " ".join(f"{a:>6s}" for a in ACT))
sel = []
for e in range(30):
    idx = np.flatnonzero((ep==e)&(x>=545)&(x<=596)&(L["mr"]<=10)&(L["mr"]>=7))
    # first pass only: stop when x decreases
    out = []
    for k, i in enumerate(idx):
        if k>0 and x[i] < x[idx[k-1]]: break
        out.append(i)
    for i in out:
        if L["mr"][i] in (8,):
            sel.append(i)
            qq = q[i]
            print(f"ep{e:2d} x{x[i]:4d} r{L['mr'][i]} " + " ".join(f"{v:6.2f}" for v in qq-qq.max()) + f" -> {ACT[act[i]]}{'*' if t['random'][i] else ''}  maxx {r['episodes'][e]['max_x']}")
sel = np.array(sel)
A = [2,4,5,7,9]; NA = [0,1,3,6,8,10,11]
holdA = np.isin(q[sel].argmax(1), A)
print("row-8 states:", len(sel), " greedy holds A:", holdA.sum())
# unit contributions to (best A action = L+A (7)) minus noop (0)
d = W8[7] - W8[0]
C = H[sel] * d[None,:]
cm_hold = C[holdA].mean(0); cm_rel = C[~holdA].mean(0)
order = np.argsort(-(cm_hold - cm_rel))[:15]
print("unit | contribution to Q[L+A]-Q[noop]: mean in A-holding states, mean in releasing states | weight diff | act(hold) act(release) | overall freq")
for h in order:
    print(f"{h:4d} | {cm_hold[h]:+6.2f} {cm_rel[h]:+6.2f} | {d[h]:+.3f} | {H[sel][holdA][:,h].mean():6.2f} {H[sel][~holdA][:,h].mean():6.2f} | {(H[:,h]>0.1).mean():.3f}")
order = np.argsort((cm_hold - cm_rel))[:8]
print("most negative:")
for h in order:
    print(f"{h:4d} | {cm_hold[h]:+6.2f} {cm_rel[h]:+6.2f} | {d[h]:+.3f} | {H[sel][holdA][:,h].mean():6.2f} {H[sel][~holdA][:,h].mean():6.2f} | {(H[:,h]>0.1).mean():.3f}")
