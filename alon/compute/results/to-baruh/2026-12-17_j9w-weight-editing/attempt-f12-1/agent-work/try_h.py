# Offline check (recorded states of call 003, network try3) of a change of the pipe logic:  c 0.35 -> C,  extra weight E on W9[2,367]
import numpy as np, sys
np.set_printoptions(precision=0, suppress=True, linewidth=250)
C, E_ = float(sys.argv[1]), float(sys.argv[2])
net = dict(np.load("work/try3.npz")); W9 = net["9.weight"]; b9 = net["9.bias"]
t = np.load("log/calls/003/trace.npz"); k = np.load("work/track_003.npz")
ep, st, x, a, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
h = t["hidden"].astype(np.float32)
# hidden recorded for the 4 new units? they are in the trace (hidden is all 512 units)
q0 = h @ W9.T + b9; a0 = q0.argmax(1)
W = W9.copy(); W[2,349] += 0.45*0.35 - 0.45*C; W[2,367] += E_
q1 = h @ W.T + b9; a1 = q1.argmax(1)
print("check: recomputed argmax equals recorded action in %.1f%% of non-random decisions" % (100*(a0==a)[~rnd].mean()))
ch = (a1 != a0)
M = q0.mean(1) > 20
pairs = {}
for i in np.flatnonzero(ch & M): pairs[(int(a0[i]), int(a1[i]))] = pairs.get((int(a0[i]), int(a1[i])),0)+1
print("changed: %d of %d ; in normal running states (mean Q>20): %d of %d %s" % (ch.sum(), len(a0), (ch&M).sum(), M.sum(), sorted(pairs.items(), key=lambda v:-v[1])[:8]))
for wall in (722, 898):
    print("=== wall", wall)
    for E in range(30):
        me = np.flatnonzero(ep==E); xe = x[me]
        at = np.flatnonzero(np.abs(xe-wall)<=1)
        if len(at) < 3: continue
        k0 = at[0]; m = me[max(0,k0-3):k0+12]
        print("ep%2d (%4d dec) row %s" % (E, len(at), " ".join("%3d"%v for v in k["row"][m])))
        print("               old %s" % " ".join("%3d"%v for v in a0[m]))
        print("               new %s" % " ".join("%3d"%v for v in a1[m]))
    for E in (21,):
        m = np.flatnonzero((ep==E)&(np.abs(x-898)<=1))
        if len(m) > 100:
            mm = m[300:324]
            print("ep21 hop cycle rows %s\n               old %s\n               new %s" % (" ".join("%3d"%v for v in k["row"][mm]), " ".join("%3d"%v for v in a0[mm]), " ".join("%3d"%v for v in a1[mm])))
            print("   new action hist over the whole stay:", np.bincount(a1[m], minlength=12))
