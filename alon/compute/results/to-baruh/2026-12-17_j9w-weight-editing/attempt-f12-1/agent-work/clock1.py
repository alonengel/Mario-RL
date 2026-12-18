import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
t = np.load("log/calls/000/trace.npz")
z = np.load("work/feat_000.npz"); feats = z["feats"]; valid = z["valid"]
ep, st, pic = t["episode"], t["step"], t["picture"]
coin = pic[:,9,29].astype(int)
lvl = np.where(coin>150, 0, np.where(coin>100, 1, 2))   # 0 bright, 1 mid, 2 dark  (newest frame)
N = len(ep)
# phase: position in cycle. Find within each episode; phase 0 = first 'mid' after bright
phase = -np.ones(N, int)
for E in range(30):
    m = np.flatnonzero(ep==E)
    l = lvl[m]; ph = -1
    for j in range(len(m)):
        if j>0 and l[j]==1 and l[j-1]==0: ph = 0
        elif ph>=0: ph += 1
        phase[m[j]] = ph if ph<12 else -1
        if ph>=12: ph = -1
ok = valid & (phase>=0)
print("phase counts", np.bincount(phase[ok], minlength=12))
print("level by phase:", [np.bincount(lvl[ok&(phase==p)],minlength=3).tolist() for p in range(12)])
np.save("work/phase_000.npy", phase)
F = feats.reshape(N,64,7,7)
res = []
for r in (0,1):
    for c in range(7):
        for ch in range(64):
            f = F[:,ch,r,c].astype(np.float32)
            mean_p = np.array([f[ok&(phase==p)].mean() for p in range(12)])
            if mean_p.max() < 0.05: continue
            # range ratio
            res.append((mean_p.max()-mean_p.min(), ch, r, c, mean_p))
res.sort(key=lambda v:-v[0])
for d, ch, r, c, mp in res[:40]:
    print("ch%2d r%d c%d  range %.2f  mean by phase %s" % (ch, r, c, d, mp))
