import numpy as np, sys
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = dict(np.load("base.npz")); W7 = w["7.weight"]; b7 = w["7.bias"]
G1 = float(sys.argv[1])
for call, netfile in (("000","base.npz"), ("001","work/try1.npz"), ("002","work/try2.npz")):
    net = dict(np.load(netfile)); W9 = net["9.weight"]; b9 = net["9.bias"]
    t = np.load("log/calls/%s/trace.npz"%call); z = np.load("work/feat_%s.npz"%call)
    feats = z["feats"].astype(np.float32); valid = z["valid"]
    ep, st, x = t["episode"], t["step"], t["x_before"]
    h = t["hidden"].astype(np.float32); q0 = h @ W9.T + b9; a0 = q0.argmax(1)
    p122 = feats @ W7[122] + b7[122]; p132 = feats @ W7[132] + b7[132]
    ind = np.clip(3*(p122-10), 0, 12); late = np.maximum(2*p122 - p132 - 40, 0); high = np.maximum(p122-22.5, 0)
    q1 = q0.copy(); q1[:,3] += G1*ind/12 - 1.5*late - 3*high; q1[:,4] += late + 2*high; a1 = q1.argmax(1)
    m = np.flatnonzero(valid & (a1!=a0) & (x>400))
    print("call", call, "changed states beyond x=400:", len(m))
    for i in m:
        print("   ep%2d s%4d x%5d old %d new %d | p122 %5.1f p132 %5.1f | q0max %5.1f q0[3] %5.1f q0[4] %5.1f" % (ep[i], st[i], x[i], a0[i], a1[i], p122[i], p132[i], q0[i].max(), q0[i,3], q0[i,4]))
