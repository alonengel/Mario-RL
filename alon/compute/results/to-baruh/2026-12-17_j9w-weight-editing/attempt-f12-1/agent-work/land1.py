import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = dict(np.load("base.npz"))
live = np.flatnonzero(np.linalg.norm(w["7.weight"],axis=1)>1)
H, L, G, R, Fa, FEAT = [], [], [], [], [], []
for call in ("000", "003"):
    t = np.load("log/calls/%s/trace.npz"%call); k = np.load("work/track_%s.npz"%call); z = np.load("work/feat_%s.npz"%call)
    ok = z["valid"] & (t["q"].mean(1) > 15) & (k["row"] >= 60)      # near ground level, normal regime
    okhi = z["valid"] & (t["q"].mean(1) > 15)
    H.append(t["hidden"].astype(np.float32)); FEAT.append(z["feats"])
    L.append(k["landed"] & ok); G.append(k["ground"] & ok); R.append(k["rising"] & okhi); Fa.append(k["falling"] & okhi)
H = np.concatenate(H); FEAT = np.concatenate(FEAT); L = np.concatenate(L); G = np.concatenate(G); R = np.concatenate(R); Fa = np.concatenate(Fa)
print("landed", L.sum(), "ground", G.sum(), "rising", R.sum(), "falling", Fa.sum())
rows = []
for u in live:
    a = H[:,u]
    rows.append((a[L].mean() - max(a[G].mean(), a[R].mean(), a[Fa].mean()), u, a[L].mean(), a[G].mean(), a[R].mean(), a[Fa].mean(), (a[L]>0).mean(), (a[G]>0).mean()))
rows.sort(key=lambda r: -r[0])
print("hidden units: landed-mean minus max(other means)")
for r in rows[:8]: print("  unit %3d  d %.1f | landed %.1f ground %.1f rising %.1f falling %.1f | frac>0 landed %.2f ground %.2f" % (r[1], r[0], r[2], r[3], r[4], r[5], r[6], r[7]))
# conv features
F = FEAT.astype(np.float32)
mL, mG, mR, mF = F[L].mean(0), F[G].mean(0), F[R].mean(0), F[Fa].mean(0)
sL, sG = F[L].std(0), F[G].std(0)
score = (mL - np.maximum(np.maximum(mG, mR), mF)) / (sL + sG + 0.3)
order = np.argsort(-score)[:25]
print("conv features best for 'landed' (index = ch*49 + row*7 + col):")
for i in order:
    ch, rc = divmod(i, 49); r, c = divmod(rc, 7)
    print("  ch%2d r%d c%d  landed %.2f±%.2f ground %.2f±%.2f rising %.2f falling %.2f | frac>0.3: landed %.2f ground %.2f rising %.2f falling %.2f" % (ch, r, c, mL[i], sL[i], mG[i], sG[i], mR[i], mF[i], (F[L][:,i]>0.3).mean(), (F[G][:,i]>0.3).mean(), (F[R][:,i]>0.3).mean(), (F[Fa][:,i]>0.3).mean()))
np.save("work/land_order.npy", order)
