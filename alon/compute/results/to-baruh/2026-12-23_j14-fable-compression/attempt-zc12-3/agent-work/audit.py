import sys, numpy as np, importlib
sys.path.insert(0, "work")
from route import *
mk = importlib.import_module(sys.argv[1])
S, C, X, EP = load_frames(mk.CALLS)
w, lms = mk.design(S, C, EP)
G = np.stack([l["g"] for l in lms]); R = np.sqrt([l["R2"] for l in lms]); lo = np.array([l["lo"] for l in lms]); lab = [l["lab"] for l in lms]
D = np.sqrt(((G[:, None] - G[None]) ** 2).sum(2))
print("look-alike landmark pairs more than 60 px apart with different labels (distance < 0.8 x larger radius):")
seen = []
for k in range(len(lms)):
    for j in range(k + 1, len(lms)):
        if abs(lo[j] - lo[k]) > 60 and lab[k] != lab[j] and D[k, j] < 0.8 * max(R[k], R[j]):
            seen.append((lo[k], lab[k], lo[j], lab[j], D[k, j], R[k], R[j], lms[k]["n"], lms[j]["n"]))
for s in seen:
    print("   S=%4.0f (%s, n=%d) ~ S=%4.0f (%s, n=%d): distance %.2f, radii %.1f / %.1f, offset %d" % (s[0], s[1], s[7], s[2], s[3], s[8], s[4], s[5], s[6], s[2] - s[0]))
