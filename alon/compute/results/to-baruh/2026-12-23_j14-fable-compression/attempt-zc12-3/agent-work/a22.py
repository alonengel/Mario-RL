import sys, numpy as np
sys.path.insert(0, "work")
from route import *
t = load(1); S = np.load("work/S1.npy")
ZONES = [(142, 224), (274, 292), (314, 342), (468, 490), (560, 622)]
q = t["q"]; act = q.argmax(1)
want = np.full(len(S), 3)
for a, b in ZONES: want[(S >= a) & (S < b)] = 4
known = S < 622
print("step-1 network on its own games (new pictures): agreement in the known part %.4f (%d frames)" % ((act[known] == want[known]).mean(), known.sum()))
for a, b, lab in segments(ZONES, 622):
    m = (S >= a) & (S < b); wa = 4 if lab == "A" else 3
    bad = m & (act != wa)
    print(f"   [{a:5.0f},{b:5.0f}) {lab}: frames {m.sum():4d} wrong {bad.sum():3d} at S={np.round(np.sort(S[bad])[:14]).tolist()}")
h2 = t["hidden"][:, 32 + 256:]
nob = (h2[:, :255] > 0).sum(1) == 0
print("frames with no landmark active: known part", (nob & known).sum(), " beyond", (nob & ~known).sum(), "of", (~known).sum())
print("beyond the known part: fraction of decisions with A (policy):", (act[~known] == 4).mean())
# stuck at pipe 4: which action
m = t["x_before"] == 898
print("at x=898: action counts", np.bincount(act[m], minlength=5), " dither unit >0:", (h2[m, 255] > 0).mean())
