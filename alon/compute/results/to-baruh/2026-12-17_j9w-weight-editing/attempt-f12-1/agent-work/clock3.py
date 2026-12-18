import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
cands = [(4,0,1),(24,0,2),(4,0,0),(48,0,1),(38,0,1),(24,0,1),(24,0,0),(53,0,0),(2,0,0),(51,0,2),(63,0,2),(63,1,1)]
rows = []
for call in ("000","001"):
    t = np.load("log/calls/%s/trace.npz"%call)
    z = np.load("work/feat_%s.npz"%call); F = z["feats"].reshape(-1,64,7,7); valid = z["valid"]
    ep, st, x, pic = t["episode"], t["step"], t["x_before"], t["picture"]
    coin = pic[:,9,29].astype(int)
    N = len(ep)
    same = lambda k: np.r_[np.zeros(k,bool), (ep[k:]==ep[:-k]) & (x[k:]==x[:-k])]
    static = valid & same(1)&same(2)&same(3)&same(4)
    # stack pattern of the coin: all four frames at the same level
    lvl = np.where(coin>150, 0, np.where(coin>100, 1, 2))
    l1 = np.r_[[9], lvl[:-1]]; l2 = np.r_[[9,9], lvl[:-2]]; l3 = np.r_[[9,9,9], lvl[:-3]]
    for wall in (594, 722, 898):
        m = static & (np.abs(x-wall)<=1)
        if m.sum() < 30: continue
        print("call %s wall %d: %d static states" % (call, wall, m.sum()))
        for (ch,r,c) in cands:
            f = F[:,ch,r,c].astype(np.float32)
            allB = m & (lvl==0)&(l1==0)&(l2==0)&(l3==0)
            DDmm = m & (lvl==2)&(l1==2)&(l2==1)&(l3==1)     # newest two dark
            mmDD = m & (lvl==1)&(l1==1)&(l2==2)&(l3==2)
            mmBB = m & (lvl==1)&(l1==1)&(l2==0)&(l3==0)
            def s_(mm): return "%.2f±%.2f(n%d)"%(f[mm].mean(), f[mm].std(), mm.sum()) if mm.sum() else "-"
            print("   ch%2d r%d c%d  allBright %s | newest2 mid(after bright) %s | newest2 dark %s | newest2 mid(after dark) %s" % (ch,r,c, s_(allB), s_(mmBB), s_(DDmm), s_(mmDD)))
