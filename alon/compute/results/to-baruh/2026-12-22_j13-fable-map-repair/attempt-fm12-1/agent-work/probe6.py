import sys; sys.path.insert(0,"work")
from lib import *; from probe import scene
import edits
w0 = dict(np.load("base.npz"))
def pipe(c0, h): return [(rr, cc, 1) for cc in (c0, c0+1) if cc < 16 for rr in range(11-h, 11)]
def stair_up(c0, base_row=10, n=8):
    """ascending stairs starting at column c0: column c0+k has height k+1"""
    ex = []
    for k in range(n):
        cc = c0+k
        if cc >= 16: break
        for rr in range(base_row-k, 11): 
            if rr >= 0: ex.append((rr, cc, 1))
    return ex
def h487(sc):
    q, h = run(w0, np.stack([sc])); return h[0,487], (h[0]>0.01).sum(), q[0]
print("unit 487 (and number of active units) for static Mario at (10,c), obstacle left edge d cells to the right")
for name, mk in (("pipe h=4", lambda c0: pipe(c0,4)), ("pipe h=3", lambda c0: pipe(c0,3)), ("pipe h=2", lambda c0: pipe(c0,2)), ("stairs", lambda c0: stair_up(c0))):
    print(name, "   d=1          d=2          d=3          d=4")
    for c in (3,4,5,6,7):
        out = []
        for d in (1,2,3,4):
            v, na, q = h487(scene([(10,c)]*4, extra=mk(c+d)))
            out.append(f"{v:5.1f} ({na:2d},{q.max():5.1f})")
        print(f"  c={c}: " + "  ".join(out))
print("Mario standing on stair step k (row 10-k), next step adjacent on the right; static")
for c in (3,4,5,6,7):
    out = []
    for k in (1,2,3):
        c0 = c-k+1   # stairs start so that column c has height k -> Mario stands at row 10-k
        ex = stair_up(c0)
        v, na, q = h487(scene([(10-k,c)]*4, extra=ex))
        out.append(f"step{k}: {v:5.1f} ({na:2d},{q.max():5.1f},{ACT[int(q.argmax())]})")
    print(f"  c={c}: " + "  ".join(out))
