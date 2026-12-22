"""Which conv3 channels tell Mario's vertical motion? Channel-level statistics on baseline states."""
import numpy as np

from conv import conv_feats, trace_stacks
from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w = dict(np.load("base.npz"))
res, t = load(0)
st, valid = trace_stacks(t)
f = conv_feats(w, st)
L = labels(t)
ok = L["ok"] & valid
cls = {
    "ground": ok & L["below"] & (L["drow"] == 0),
    "rise": ok & (L["drow"] < 0),
    "fall_air": ok & (L["drow"] > 0) & ~L["below"],
    "fall_land": ok & (L["drow"] > 0) & L["below"],
    "air_same": ok & ~L["below"] & (L["drow"] == 0),
}
names = list(cls)
print(names, [int(cls[k].sum()) for k in names])
s = f.sum(axis=(2, 3))  # (N, 64) sum over the map
mx = f.max(axis=(2, 3))
print("per channel: mean of the map-sum in each class | fraction of states with max > 0.3 in each class")
for c in range(64):
    ms = np.array([s[cls[k], c].mean() for k in names])
    fr = np.array([(mx[cls[k], c] > 0.3).mean() for k in names])
    print(f"ch {c:2d} sum {ms}  on {fr}")
