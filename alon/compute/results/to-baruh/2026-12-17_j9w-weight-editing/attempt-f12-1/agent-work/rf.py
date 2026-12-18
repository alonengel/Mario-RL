# Do conv features / hidden units tell RISING from FALLING next to a pipe? (hop cycles recorded at pipes 3 and 4)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
w = dict(np.load("base.npz"))
live = np.flatnonzero(np.linalg.norm(w["7.weight"],axis=1)>1)
sets = []
for call, E, wall in (("001", 14, 722), ("002", 21, 898), ("003", 21, 898)):
    t = np.load("log/calls/%s/trace.npz"%call); k = np.load("work/track_%s.npz"%call); z = np.load("work/feat_%s.npz"%call)
    ep, x = t["episode"], t["x_before"]
    row = k["row"]; good = k["score"] > 0.8
    prow = np.r_[row[0], row[:-1]]; pgood = np.r_[False, good[:-1]]
    m = (ep==E) & (np.abs(x-wall)<=1) & good & pgood & z["valid"]
    rising = m & (row <= prow - 2) & (row < 66)
    falling = m & (row >= prow + 2) & (row < 66)
    ground = m & (row >= 66) & (prow >= 66)
    landed = m & (row >= 66) & (prow <= 64)
    print("call %s ep %d wall %d: rising %d falling %d ground %d landed %d | rows rising %s falling %s" % (call, E, wall, rising.sum(), falling.sum(), ground.sum(), landed.sum(), np.unique(row[rising])[:8], np.unique(row[falling])[:8]))
    sets.append((call, E, t["hidden"].astype(np.float32), z["feats"].astype(np.float32), rising, falling, ground, landed))
for call, E, H, F, rising, falling, ground, landed in sets:
    print("== call %s ep %d" % (call, E))
    d = (H[rising][:,live].mean(0) - H[falling][:,live].mean(0)) / (H[rising][:,live].std(0) + H[falling][:,live].std(0) + 0.5)
    o = np.argsort(-np.abs(d))[:6]
    print("   hidden units rising vs falling:", [(int(live[j]), round(float(H[rising][:,live[j]].mean()),1), round(float(H[falling][:,live[j]].mean()),1), round(float(H[ground][:,live[j]].mean()),1), round(float(H[landed][:,live[j]].mean()),1)) for j in o], "(unit, rising, falling, ground, landed)")
    mR, mF, mG, mL = F[rising].mean(0), F[falling].mean(0), F[ground].mean(0), F[landed].mean(0)
    sR, sF = F[rising].std(0), F[falling].std(0)
    sc = (mF - np.maximum(mR, mG)) / (sR + sF + F[ground].std(0) + 0.2)      # high when falling, low when rising or on the ground
    o = np.argsort(-sc)[:10]
    for i in o:
        ch, rc = divmod(int(i), 49); r, c = divmod(rc, 7)
        print("   falling-feature ch%2d r%d c%d: falling %.2f±%.2f rising %.2f±%.2f ground %.2f±%.2f landed %.2f" % (ch, r, c, mF[i], sF[i], mR[i], sR[i], mG[i], F[ground][:,i].std(), mL[i]))
