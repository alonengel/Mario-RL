import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
S = L["same4"]
q = t["q"]
seen = {}
for i in np.flatnonzero(S):
    seen.setdefault(t["picture"][i].tobytes(), []).append(i)
print("same4 states:", S.sum(), "unique:", len(seen))
print("                                        " + " ".join(f"{a:>6s}" for a in ACT))
for key, ii in sorted(seen.items(), key=lambda kv: -len(kv[1]))[:40]:
    i = ii[0]; qq = q[i]
    print(f"n={len(ii):4d} ep{t['episode'][i]:2d} x{t['x_before'][i]:5d} M@({L['mr'][i]:2d},{L['mc'][i]:2d}) g{int(L['ground'][i])} wr{int(L['wall_r'][i])} wl{int(L['wall_l'][i])} " + " ".join(f"{v:6.2f}" for v in qq-qq.max()) + f" max={qq.max():.1f}")
# show the top-3 pictures
for key, ii in sorted(seen.items(), key=lambda kv: -len(kv[1]))[:3]:
    print(show(t["picture"][ii[0]])); print()
