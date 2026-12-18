import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = dict(np.load("base.npz")); W9 = w["9.weight"]; b9 = w["9.bias"]
for call in ("001", "000"):
    t = np.load("log/calls/%s/trace.npz"%call)
    z = np.load("work/pre2_%s.npz"%call); pre = z["pre"]; units = list(z["units"]); valid = z["valid"]
    P = {u: pre[:,i] for i,u in enumerate(units)}
    h = t["hidden"].astype(np.float32); x = t["x_before"]; ep = t["episode"]; st = t["step"]
    q0 = h @ W9.T + b9; a0 = q0.argmax(1)          # what the base network would choose in these states
    s = h[:,349]; d = h[:,463]
    A_, K_, c_ = 0.25, 0.45, 0.93
    q1 = q0.copy(); q1[:,[1,3,4]] += A_*s[:,None]; q1[:,2] += (A_-K_*c_)*s + K_*d; a1 = q1.argmax(1)
    Aset = np.isin(a0, [2,4,5,7,9]); nonA1 = np.isin(a1, [0,1,3,6,8,10,11])
    harm = valid & Aset & nonA1 & (q0.max(1) > 10) & (s > 0.5)
    good = valid & (q0.max(1) < 8) & (s > 10)
    print("call", call, "harm states (A -> nonA with prospects):", harm.sum(), " good (hopeless) states:", good.sum())
    print("   harm: s pct", np.percentile(s[harm],[0,10,50,90,100]), " qmax pct", np.percentile(q0.max(1)[harm],[0,10,50,90,100]))
    for names, mu, th in [((267,471),0.25,3),((267,471),0.5,3),((267,471),0.5,0),((267,471,102,313),0.25,2),((267,471,102,313,79),0.3,0),((267,),0.7,2),((267,),1.0,0)]:
        Msum = sum(P[u] for u in names)
        N = np.maximum(P[349] - mu*Msum - th, 0)
        print("   gate %s mu=%.2f th=%d | harm: N>0 in %3.0f%%, N pct %s | good: N/s pct %s, N>0 %.0f%%" % (names, mu, th, 100*(N[harm]>0).mean(), np.percentile(N[harm],[50,75,90,100]), np.percentile((N/np.maximum(s,1e-6))[good],[1,10,50,90,99]), 100*(N[good]>0).mean()))
