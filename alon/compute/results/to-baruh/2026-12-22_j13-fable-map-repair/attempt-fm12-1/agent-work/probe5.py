import sys; sys.path.insert(0,"work")
from lib import *; from probe import scene
import edits
w0 = dict(np.load("base.npz"))
def pipe(c0, h): return [(rr, cc, 1) for cc in (c0, c0+1) if cc < 16 for rr in range(11-h, 11)]
def rep(name, sc):
    q, h = run(w0, np.stack([sc])); q = q[0]; h = h[0]
    o = np.argsort(-q)
    print(f"  {name:44s} n_act {(h>0.01).sum():3d} bb {h[edits.BB].sum():6.1f} qmax {q.max():6.1f} | top: " + ", ".join(f"{ACT[a]} {q[a]-q.max():+.2f}" for a in o[:4]) + f" | L {q[6]-q.max():+.2f} R+A+B {q[4]-q.max():+.2f}")
for hgt in (4, 2):
  for cw in (6, 7, 8, 9):      # left edge column of the pipe; Mario stuck at cw-1
    print(f"pipe height {hgt}, left edge at col {cw}:")
    c = cw-1
    rep(f"frozen adjacent M@(10,{c})", scene([(10,c)]*4, extra=pipe(cw,hgt)))
    rep(f"just moved left to (10,{c-1}) [1 frame]", scene([(10,c)]*3+[(10,c-1)], extra=pipe(cw,hgt)))
    rep(f"moved left to (10,{c-1}) [2 frames]", scene([(10,c)]*2+[(10,c-1)]*2, extra=pipe(cw,hgt)))
    rep(f"static at (10,{c-1}) (d=2)", scene([(10,c-1)]*4, extra=pipe(cw,hgt)))
    rep(f"just moved left to (10,{c-2}) from {c-1}", scene([(10,c-1)]*3+[(10,c-2)], extra=pipe(cw,hgt)))
    rep(f"static at (10,{c-2}) (d=3)", scene([(10,c-2)]*4, extra=pipe(cw,hgt)))
    rep(f"static at (10,{c-3}) (d=4)", scene([(10,c-3)]*4, extra=pipe(cw,hgt)))
    rep(f"moving right {c-3}->{c-2} (d=3)", scene([(10,c-3)]*3+[(10,c-2)], extra=pipe(cw,hgt)))
    rep(f"moving right {c-2}->{c-1} (d=2)", scene([(10,c-2)]*3+[(10,c-1)], extra=pipe(cw,hgt)))
    rep(f"moving right {c-1}->{c} (arrive adjacent)", scene([(10,c-1)]*3+[(10,c)], extra=pipe(cw,hgt)))
    rep(f"in air beside pipe M@(9,{c}) rising from 10", scene([(10,c)]*3+[(9,c)], extra=pipe(cw,hgt)))
    rep(f"in air beside pipe M@(8,{c}) rising", scene([(10,c),(10,c),(9,c),(8,c)], extra=pipe(cw,hgt)))
    rep(f"falling beside pipe M@(9,{c}) from 8", scene([(7,c),(7,c),(8,c),(9,c)], extra=pipe(cw,hgt)))
    rep(f"landed beside pipe M@(10,{c}) from 9", scene([(8,c),(9,c),(10,c),(10,c)], extra=pipe(cw,hgt)))
