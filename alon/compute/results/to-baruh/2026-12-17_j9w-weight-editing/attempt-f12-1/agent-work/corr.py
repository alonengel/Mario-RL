# Offline look at a "pipe comes into range -> do not press right+A+B yet" bias (bump on unit 322's pre-activation).
import numpy as np, sys, json
np.set_printoptions(precision=1, suppress=True, linewidth=250)
lo, mid, hi, G = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
base = dict(np.load("base.npz")); W7 = base["7.weight"]; b7 = base["7.bias"]
net = dict(np.load("work/try5.npz")); W9 = net["9.weight"]; b9 = net["9.bias"]
for call in ("005",):
    t = np.load("log/calls/%s/trace.npz"%call); z = np.load("work/feat_%s.npz"%call); k = np.load("work/track_%s.npz"%call)
    ep, st, x, a, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
    h = t["hidden"].astype(np.float32); v = z["valid"]
    q0 = h @ W9.T + b9; a0 = q0.argmax(1)
    p = z["feats"].astype(np.float32) @ W7[322] + b7[322]
    # trapezoid: 0 below lo, rises to 1 at mid.., flat, falls to 0 at hi  (built from 4 ReLUs in the real edit)
    w_ = (mid - lo)
    bump = (np.maximum(p-lo,0) - np.maximum(p-mid,0) - np.maximum(p-(hi-w_),0) + np.maximum(p-hi,0)) / w_
    q1 = q0.copy(); q1[:,4] -= G*bump; a1 = q1.argmax(1)
    ch = v & (a1 != a0)
    Aset = np.isin(a1, [2,5,7,9])
    print("bump on p322: lo %.0f mid %.0f hi %.0f, Q[4] -= %.1f*bump | changed %d of %d: to another A action %d, to a no-A action %d" % (lo, mid, hi, G, ch.sum(), v.sum(), (ch&Aset).sum(), (ch&~Aset).sum()))
    print("   by x-bin(50): to no-A:", dict(zip(*np.unique(x[ch&~Aset]//50*50, return_counts=True))), "| to other A:", dict(zip(*np.unique(x[ch&Aset]//50*50, return_counts=True))))
    for E in (23, 26, 10, 22, 17, 20, 7, 12, 3, 5, 9, 4):
        m = np.flatnonzero((ep==E)&(x>=628)&(x<=700)&v)
        print("   ep%2d x %s | row %s | old %s | new %s" % (E, x[m], k["row"][m], a0[m], a1[m]))
    # flights over pipe 2 and pipe 4 approach: decisions changed in x 500-600 and 800-900 with rows
    for lo_x, hi_x in ((500, 600), (800, 900)):
        m = np.flatnonzero(ch & (x>=lo_x) & (x<hi_x))
        print("   changed decisions in x %d-%d: %d" % (lo_x, hi_x, len(m)))
        for i in m[:14]:
            print("      ep%2d x%4d row %2d old %d new %d | p322 %.0f | margin q4-next %.1f" % (ep[i], x[i], k["row"][i], a0[i], a1[i], p[i], q0[i,4]-np.sort(q0[i])[-2]))
    for lo_x, hi_x in ((0, 500), (900, 1300)):
        m = np.flatnonzero(ch & (x>=lo_x) & (x<hi_x))
        print("   changed decisions in x %d-%d: %d" % (lo_x, hi_x, len(m)))
        for i in m[:40]:
            print("      ep%2d x%4d row %2d old %d new %d | p322 %.0f | margin q4-next %.1f | qmax %.0f" % (ep[i], x[i], k["row"][i], a0[i], a1[i], p[i], q0[i,4]-np.sort(q0[i])[-2], q0[i].max()))
