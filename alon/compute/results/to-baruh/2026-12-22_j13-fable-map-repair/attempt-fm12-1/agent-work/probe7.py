"""Hand-built 'frozen against a wall' detector: static local scenes -> conv3 template. Evaluated on recorded states."""
import sys; sys.path.insert(0,"work")
from lib import *; from probe import scene
from lab import labels
import edits
w0 = dict(np.load("base.npz"))
def pipe(c0, h): return [(rr, cc, 1) for cc in (c0, c0+1) if cc < 16 for rr in range(11-h, 11)]
def stair(c0, n=6):
    ex = []
    for k in range(n):
        cc = c0+k
        if cc >= 16: break
        for rr in range(10-k, 11): ex.append((rr, cc, 1))
    return ex
def F1(sc): return feats(w0, np.stack([sc]))[0].astype(np.float64)
def local_mask(r, c):
    m = np.zeros((7,8), bool)
    for i in range(7):
        for j in range(8):
            if abs(2*i - r) <= 1 and -1 <= 2*j - c <= 2: m[i,j] = True     # cells looking at Mario and the cell to his right
    return m
def build(cols=(3,4,5,6,7,8)):
    W = np.zeros((64,7,8)); info = []
    for c in cols:
        for name, ob in (("pipe4", pipe(c+1,4)), ("pipe3", pipe(c+1,3)), ("pipe2", pipe(c+1,2)), ("stair", stair(c+1))):
            pos = F1(scene([(10,c)]*4, extra=ob))                      # frozen, adjacent
            neg = [F1(scene([(10,c-1)]*4, extra=ob)),                  # frozen one cell further left
                   F1(scene([(8,c),(9,c),(10,c),(10,c)], extra=ob)),   # just landed beside it
                   F1(scene([(10,c-1)]*3+[(10,c)], extra=ob)),         # just arrived
                   F1(scene([(10,c)]*4))]                              # no obstacle
            m = local_mask(10, c)
            d = (pos - np.mean(neg, axis=0)) * m[None]
            d = np.maximum(d, 0)                                       # keep only features that are stronger in the target scene
            s = (d*pos).sum()
            if s <= 0: continue
            d = d / s                                                  # response 1 on the target scene
            W += d
            info.append((c, name, [float((d*x).sum()) for x in neg]))
    return W, info
if __name__ == "__main__":
    W, info = build()
    for c, name, negs in info: print(f"c={c} {name}: single-template response to distractors (frozen d=2, landed, arrived, no obstacle): " + " ".join(f"{v:.2f}" for v in negs))
    np.save("work/Wfa.npy", W)
    for call in ("000","001"):
        t, r = load(call); L = labels(t); S, valid = stacks(t)
        F = feats(w0, S).reshape(len(S), -1).astype(np.float64)
        z = F @ W.reshape(-1)
        H = t["hidden"]; bs = H[:,edits.BB].sum(1); silent = bs<5
        fa = L["same4"] & L["ground"] & L["wall_r"]
        def q(m): return f"n={m.sum():5d} " + (" ".join(f"{x:5.2f}" for x in np.quantile(z[m],[0,.05,.25,.5,.75,.95,1])) if m.sum() else "")
        print(f"== call {call}  (summed unit response z; quantiles 0,5,25,50,75,95,100)")
        print("  frozen adjacent on ground:           ", q(fa&valid))
        for c in range(3,9): 
            m = fa&valid&(L["mc"]==c)
            if m.sum(): print(f"     ... Mario col {c}, rows {sorted(set(L['mr'][m]))}: ", q(m))
        print("  silent, not frozen-adjacent, ground:  ", q(silent&~fa&L["ground"]&valid))
        print("  silent, air:                          ", q(silent&L["air"]&valid))
        print("  semi (5<bs<150), not frozen-adjacent: ", q((bs>=5)&(bs<=150)&~fa&valid))
        print("  normal (bs>150):                      ", q((bs>150)&valid))
