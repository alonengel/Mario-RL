"""Process a new call: camera position of each picture (consistent with the earlier calls), panorama, tracking.
usage: ingest.py NEW OLD [OLD ...]"""
import sys, json, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
from proc import estimate, pano_all
from align import refine_free, leader_track

new = int(sys.argv[1]); old = [int(a) for a in sys.argv[2:]]
ts_old = [load(c) for c in old]; Ss_old = [np.load(f"work/S{c}.npy") for c in old]
Pref, cnt = pano_all(ts_old, Ss_old)
t = load(new)
S = estimate(t, Pref, Pref.shape[1])
res = json.load(open(f"log/calls/{new:03d}/result.json"))["episodes"]
order = np.argsort([-r["max_x"] for r in res])
frontier = np.flatnonzero(~np.isnan(Pref[40])).max()
print("old panorama reaches", frontier, "; leaders:", [(int(e), res[e]["max_x"]) for e in order[:3]], flush=True)
# the leader (furthest game) defines the new territory; the others are matched to it
leader = int(order[0])
m, Sl = leader_track(t, leader, Pref, S)
S[m] = Sl
sub = {k: t[k][m] for k in ("picture", "x_before", "episode")}
Pl, cl = build_pano(sub, Sl, width=Pref.shape[1])
Pref2 = np.where(np.isnan(Pref), Pl, Pref)
for it in range(3):
    S = refine_free(t, Pref2, S)
    S[m] = Sl
np.save(f"work/S{new}.npy", S)
P, cnt = pano_all(ts_old + [t], Ss_old + [S])
np.save("work/P_all.npy", P)
M, E = track_all(t, P, S)
np.save(f"work/M{new}.npy", M); np.save(f"work/E{new}.npy", E)
Pd = np.nan_to_num(P, nan=0)
top = int(np.flatnonzero(cnt > 0).max()) + 1
strips = [Pd[:, a:a + 1100:2] for a in range(0, top, 1100)]
wmax = max(s.shape[1] for s in strips)
img = np.concatenate([np.pad(s, ((0, 4), (0, wmax - s.shape[1]))) for s in strips], 0)
save_png(f"work/pano_{new}.png", up(img.astype(np.uint8), 2))
print("done; max camera", S.max(), "panorama reaches", top)
