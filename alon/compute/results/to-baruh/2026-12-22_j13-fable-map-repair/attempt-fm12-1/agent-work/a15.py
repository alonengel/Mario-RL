import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]
BB = [426,350,338,480,79,454,508,116,180,60,63,266,90,57]
S = L["same4"]
seen = {}
for i in np.flatnonzero(S): seen.setdefault(t["picture"][i].tobytes(), []).append(i)
print("frozen unique states: n, ep, x, M, ground, wall_r, wall_l | n_active, backbone sum, qmax, greedy action | active units")
for key, ii in sorted(seen.items(), key=lambda kv: -len(kv[1])):
    i = ii[0]
    act = np.flatnonzero(H[i]>0.01)
    print(f"n={len(ii):4d} ep{t['episode'][i]:2d} x{t['x_before'][i]:5d} M@({L['mr'][i]:2d},{L['mc'][i]:2d}) g{int(L['ground'][i])} wr{int(L['wall_r'][i])} wl{int(L['wall_l'][i])} | {len(act):3d} {H[i,BB].sum():7.1f} {q[i].max():6.1f} {ACT[int(q[i].argmax())]:6s} | " + " ".join(f"{h}:{H[i,h]:.1f}" for h in act[:8]))
# distribution of backbone sum in non-frozen states
bs = H[:,BB].sum(1)
print("backbone sum quantiles non-frozen:", np.quantile(bs[~S], [0,0.001,0.01,0.05,0.25,0.5,0.75,1]))
print("backbone sum quantiles frozen:", np.quantile(bs[S], [0,0.25,0.5,0.75,0.9,0.99,1]))
# non-frozen states with low backbone
low = np.flatnonzero((~S) & (bs<5))
print("non-frozen with backbone<5:", len(low), " by episode:", np.bincount(t["episode"][low], minlength=30))
