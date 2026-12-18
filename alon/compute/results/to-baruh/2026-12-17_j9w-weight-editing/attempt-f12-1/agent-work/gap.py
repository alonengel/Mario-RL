import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
w = dict(np.load("base.npz")); W9 = w["9.weight"]; b9 = w["9.bias"]
for call in ("000", "001"):
    t = np.load("log/calls/%s/trace.npz"%call)
    ep, st, x, a, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
    h = t["hidden"].astype(np.float32); q0 = h @ W9.T + b9
    N = len(ep)
    # static: x unchanged over the previous 4 and next 1 decisions, no A-press-after-nonA in the last 6 decisions (so not hopping)
    same = lambda k: np.r_[np.zeros(k,bool), (ep[k:]==ep[:-k]) & (x[k:]==x[:-k])]
    static = same(1)&same(2)&same(3)&same(4)
    isA = np.isin(a,[2,4,5,7,9])
    held = np.ones(N,bool); rel = np.ones(N,bool)
    for k in range(1,7):
        held &= np.r_[np.zeros(k,bool), isA[:-k]]       # A in all of the last 6 decisions -> standing with A held
        rel  &= np.r_[np.zeros(k,bool), ~isA[:-k]]      # no A in the last 6 decisions -> standing with A released
    b = h[:,367]
    fam = q0[:,[1,2,3,4]].max(1); pack = q0[:,[0,5,6,7,8,9,10,11]].max(1)
    g = np.maximum(q0[:,1],q0[:,3]) - np.maximum(q0[:,2],q0[:,4])
    for wall in (434, 594, 722, 898):
        for E in range(30):
            for nm, cond in (("A held", held), ("A free", rel)):
                m = static & cond & (ep==E) & (np.abs(x-wall)<=1) & (b > 3)
                if m.sum() < 6: continue
                need = (pack[m]-fam[m])/b[m]
                print("call %s wall %d ep %2d %-6s n=%4d | b367 %4.1f..%4.1f | gap(nonA-A within right family) pct5 %.2f med %.2f pct95 %.2f max %.2f | A2 needed (pack-fam)/b: med %.2f max %.2f | gap/b med %.3f pct95 %.3f" % (
                    call, wall, E, nm, m.sum(), b[m].min(), b[m].max(), np.percentile(g[m],5), np.median(g[m]), np.percentile(g[m],95), g[m].max(), np.median(need), need.max(), np.median(g[m]/b[m]), np.percentile(g[m]/b[m],95)))
