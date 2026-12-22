import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
def info(call):
    t, r = load(call); L = labels(t); S, valid = stacks(t)
    H = t["hidden"]; bs = H[:,edits.BB].sum(1); n = len(S)
    def mp(p):
        rc = np.argwhere(p==3); return tuple(rc[-1]) if len(rc) else None
    cells = [[mp(S[i,k]) for k in range(4)] for i in range(n)]
    moved = np.array([len(set(c))>1 for c in cells])
    hmove = np.array([c[3] is not None and any(c[k] is not None and c[k][1]!=c[3][1] for k in range(3)) for c in cells])   # column changed
    vmove = np.array([c[3] is not None and any(c[k] is not None and c[k][0]!=c[3][0] for k in range(3)) for c in cells])   # row changed
    return t, L, H, bs, valid, moved, hmove, vmove
for call in ("000","001"):
    t, L, H, bs, valid, moved, hmove, vmove = info(call)
    silent = (bs<5) & valid
    A = silent & ~moved; B = silent & moved; Bh = silent & hmove & ~vmove & L["ground"]; Bv = silent & vmove
    print(f"== call {call}: silent static {A.sum()}, silent moved {B.sum()} (ground horizontal only {Bh.sum()}, vertical {Bv.sum()})")
    fa = (H[A]>0.3).mean(0); fb = (H[B]>0.3).mean(0); fh = (H[Bh]>0.3).mean(0) if Bh.sum() else fb*0; fv = (H[Bv]>0.3).mean(0)
    order = np.argsort(-(fb-fa))[:14]
    print("unit | frac>0.3: static moved hmove(ground) vmove | mean act: static moved hmove vmove")
    for h in order:
        print(f"{h:4d} | {fa[h]:.2f} {fb[h]:.2f} {fh[h]:.2f} {fv[h]:.2f} | {H[A][:,h].mean():5.2f} {H[B][:,h].mean():5.2f} {(H[Bh][:,h].mean() if Bh.sum() else 0):5.2f} {H[Bv][:,h].mean():5.2f}")
    print("number of active units (median): static", np.median((H[A]>0.01).sum(1)), "moved", np.median((H[B]>0.01).sum(1)))
