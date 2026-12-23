import sys, numpy as np
sys.path.insert(0, "work")
from route import *
S, C, X, EP = load_frames([0])
ZONES = [(142, 224), (274, 292), (314, 342), (468, 490), (560, 622)]
lms = make_landmarks(ZONES, 622, S, C, EP)
G = np.stack([l["g"] for l in lms])
np.set_printoptions(linewidth=250, precision=2, suppress=True)
print(" lo   hi  lab  n   d_prev d_next  rms_dist  p90_dist  max_dist  (distance of the bin's frames to the landmark)")
for k, l in enumerate(lms):
    m = (S >= l["lo"]) & (S < l["hi"])
    d = np.sqrt(((C[m] - l["g"]) ** 2).sum(1))
    dp = np.linalg.norm(G[k] - G[k - 1]) if k > 0 else np.nan
    dn = np.linalg.norm(G[k + 1] - G[k]) if k + 1 < len(lms) else np.nan
    print(f"{l['lo']:5.0f} {l['hi']:5.0f} {l['lab']} {l['n']:4d}   {dp:5.2f}  {dn:5.2f}    {np.sqrt((d**2).mean()):5.2f}    {np.percentile(d, 90):5.2f}    {d.max():5.2f}")
