import sys; sys.path.insert(0,"work")
from lib import *; from probe import scene
w5 = dict(np.load("work/try5.npz"))
def ed(beta):
    w = {k: v.copy() for k, v in w5.items()}; w["8.weight"][3, 487] += np.float32(beta); return w
def pipe(c0, h): return [(rr, cc, 1) for cc in (c0, c0+1) if cc < 16 for rr in range(11-h, 11)]
def valley():   # left staircase cols 1-4 (heights 1-4), valley cols 5-6, right staircase cols 7-10 (heights 4..1)
    ex = []
    for k, c in enumerate((1,2,3,4)):
        for rr in range(10-k, 11): ex.append((rr, c, 1))
    for k, c in enumerate((7,8,9,10)):
        for rr in range(7+k, 11): ex.append((rr, c, 1))
    return ex
def rep(name, sc, betas=(0.0, 0.06, 0.1)):
    out = []
    for b in betas:
        q, h = run(ed(b), np.stack([sc])); q = q[0]; o = np.argsort(-q)
        out.append(f"{ACT[o[0]]:6s}(+{q[o[0]]-q[o[1]]:.2f} over {ACT[o[1]]})")
    q, h = run(w5, np.stack([sc]))
    print(f"  {name:36s} h487={h[0,487]:5.1f} n_act={(h[0]>0.01).sum():2d} | " + " | ".join(out))
for cw in (7, 6):
    c = cw-1; ob = pipe(cw, 4)
    print(f"pipe h=4 at col {cw}; Mario stuck at col {c}.   columns: beta = 0, 0.06, 0.1")
    rep("frozen adjacent", scene([(10,c)]*4, extra=ob))
    rep("just moved left (1 frame)", scene([(10,c)]*3+[(10,c-1)], extra=ob))
    rep("moved left (2 frames)", scene([(10,c)]*2+[(10,c-1)]*2, extra=ob))
    rep("moved left (3 frames)", scene([(10,c)]+[(10,c-1)]*3, extra=ob))
    rep("static one cell left (d=2)", scene([(10,c-1)]*4, extra=ob))
    rep("arrive adjacent from left (1 frame)", scene([(10,c-1)]*3+[(10,c)], extra=ob))
    rep("arrive adjacent (2 frames)", scene([(10,c-1)]*2+[(10,c)]*2, extra=ob))
    rep("arrive adjacent (3 frames)", scene([(10,c-1)]+[(10,c)]*3, extra=ob))
    rep("rising beside (10,10,10,9)", scene([(10,c)]*3+[(9,c)], extra=ob))
    rep("rising beside (10,10,9,8)", scene([(10,c)]*2+[(9,c),(8,c)], extra=ob))
    rep("rising beside (10,9,8,7)", scene([(10,c),(9,c),(8,c),(7,c)], extra=ob))
    rep("rising beside (9,8,7,6)", scene([(9,c),(8,c),(7,c),(6,c)], extra=ob))
print("valley (stairs both sides), Mario at col 5 (left cell) / col 6 (right cell, adjacent to right wall)")
ob = valley()
rep("frozen at col 5", scene([(10,5)]*4, extra=ob))
rep("moving right 5->6 (1 frame)", scene([(10,5)]*3+[(10,6)], extra=ob))
rep("moving right 5->6 (2 frames)", scene([(10,5)]*2+[(10,6)]*2, extra=ob))
rep("frozen at col 6", scene([(10,6)]*4, extra=ob))
rep("moved left 6->5 (1 frame)", scene([(10,6)]*3+[(10,5)], extra=ob))
rep("rising at col 6 (10,10,10,9)", scene([(10,6)]*3+[(9,6)], extra=ob))
rep("rising at col 6 (10,10,9,8)", scene([(10,6)]*2+[(9,6),(8,6)], extra=ob))
rep("rising at col 6 (10,9,8,7)", scene([(10,6),(9,6),(8,6),(7,6)], extra=ob))
rep("rising at col 6 (9,8,7,6)", scene([(9,6),(8,6),(7,6),(6,6)], extra=ob))
rep("rising at col 5 (10,10,10,9)", scene([(10,5)]*3+[(9,5)], extra=ob))
rep("rising at col 5 (10,10,9,8)", scene([(10,5)]*2+[(9,5),(8,5)], extra=ob))
