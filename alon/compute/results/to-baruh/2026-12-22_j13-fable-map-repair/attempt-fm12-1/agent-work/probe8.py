import sys; sys.path.insert(0,"work")
from lib import *; from probe import scene
import edits
w0 = dict(np.load("base.npz"))
w2 = edits.e2_no_A_unless_rising(edits.e3_no_left(w0, 2.0), 2.5, 0.05)
def pipe(c0, h): return [(rr, cc, 1) for cc in (c0, c0+1) if cc < 16 for rr in range(11-h, 11)]
def rep(name, sc):
    out = []
    for w in (w0, w2):
        q, h = run(w, np.stack([sc])); q = q[0]; h = h[0]
        o = np.argsort(-q)
        out.append(f"{ACT[o[0]]:6s} (2nd {ACT[o[1]]} {q[o[1]]-q[o[0]]:+.2f})")
    q, h = run(w0, np.stack([sc])); h = h[0]
    print(f"  {name:38s} bb {h[edits.BB].sum():6.1f} asc {h[edits.ASC].sum():5.1f} | base: {out[0]:30s} | edited: {out[1]}")
for hgt in (4,):
  for cw in (6, 7, 8, 9):
    c = cw-1
    print(f"pipe height {hgt}, left edge at col {cw} (Mario col {c}):")
    rep("rising (10->9)", scene([(10,c)]*3+[(9,c)], extra=pipe(cw,hgt)))
    rep("rising (10,10,9,8)", scene([(10,c),(10,c),(9,c),(8,c)], extra=pipe(cw,hgt)))
    rep("rising (10,9,8,7)", scene([(10,c),(9,c),(8,c),(7,c)], extra=pipe(cw,hgt)))
    rep("rising (9,8,7,7)", scene([(9,c),(8,c),(7,c),(7,c)], extra=pipe(cw,hgt)))
    rep("rising (8,7,7,6)", scene([(8,c),(7,c),(7,c),(6,c)], extra=pipe(cw,hgt)))
    rep("falling (7,7,8,9)", scene([(7,c),(7,c),(8,c),(9,c)], extra=pipe(cw,hgt)))
    rep("landed (8,9,10,10)", scene([(8,c),(9,c),(10,c),(10,c)], extra=pipe(cw,hgt)))
    rep("frozen adjacent", scene([(10,c)]*4, extra=pipe(cw,hgt)))
print("open ground, Mario col 7, scrolling right (solid block passing overhead for motion), falling vs rising:")
def scroll(hist):
    m = np.zeros((4,13,16), np.uint8); m[:,11:13,:] = 1
    for k in range(4):
        m[k, 7, 12-k] = 1          # a block that shifts one column left per frame = scrolling
        r_, c_ = hist[k]; m[k, r_, c_] = 3
    return m
rep("running on ground", scroll([(10,7)]*4))
rep("rising 10,9,8,7", scroll([(10,7),(9,7),(8,7),(7,7)]))
rep("apex 8,7,7,7", scroll([(8,7),(7,7),(7,7),(7,7)]))
rep("falling 7,7,8,9", scroll([(7,7),(7,7),(8,7),(9,7)]))
rep("falling 7,8,9,10 (landing)", scroll([(7,7),(8,7),(9,7),(10,7)]))
rep("landed 8,9,10,10", scroll([(8,7),(9,7),(10,7),(10,7)]))
