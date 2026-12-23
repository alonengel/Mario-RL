import sys, numpy as np
sys.path.insert(0, "work")
from route import *
t = load(0); S = np.load("work/S0.npy"); C = t["hidden"][:, :32].astype(np.float64); ep = t["episode"]
same = np.r_[False, ep[1:] == ep[:-1]]
dS = np.r_[0, S[1:] - S[:-1]]; dS[~same] = 0
# camera movement over the last 3 decisions (the 4 stacked pictures span 3 decisions)
dS3 = np.zeros(len(S))
for i in range(len(S)):
    j = i
    while j > 0 and i - j < 3 and ep[j - 1] == ep[i]: j -= 1
    dS3[i] = S[i] - S[j]
np.set_printoptions(linewidth=250, precision=2, suppress=True)
diffs = []
for a, b in ((316, 330), (474, 488), (600, 614), (0, 1)):
    m = (S >= a) & (S < b)
    st = m & (dS3 == 0); mv = m & (dS3 >= 15)
    print(f"S in [{a},{b}): static frames {st.sum()}, moving frames {mv.sum()}")
    if st.sum() and mv.sum():
        d = C[st].mean(0) - C[mv].mean(0)
        diffs.append(d)
        print("   static - moving:", d, " norm %.2f" % np.linalg.norm(d))
if len(diffs) >= 2:
    for i in range(len(diffs)):
        for j in range(i + 1, len(diffs)):
            print("cosine between differences", i, j, "%.2f" % (diffs[i] @ diffs[j] / np.linalg.norm(diffs[i]) / np.linalg.norm(diffs[j])))
# partially moving: by camera speed over last 3 decisions at S 330..470
m = (S >= 340) & (S < 470)
print("camera movement over 3 decisions in S 340..470: percentiles", np.percentile(dS3[m], [5, 25, 50, 75, 95]))
