import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make1
S0, C0, X0, EP0 = load_frames([0])
w, lms = make1.design(S0, C0, EP0)
G = np.stack([l["g"] for l in lms]); R = np.sqrt([l["R2"] for l in lms]); lo = np.array([l["lo"] for l in lms])
S1, C1, X1, EP1 = load_frames([1])
D = np.sqrt(((C1[:, None, :] - G[None]) ** 2).sum(2))        # frames x landmarks
rel = D / R[None]
k = rel.argmin(1)
print("call-1 frames by camera region: median distance to the nearest step-1 landmark (in units of its radius), and which landmark (its S)")
for a in range(0, 1320, 60):
    m = (S1 >= a) & (S1 < a + 60)
    if m.sum() == 0: continue
    kk = np.bincount(k[m], minlength=len(lms)).argmax()
    print(f"  S {a:4d}-{a+60:4d}: n={m.sum():5d}  rel dist median {np.median(rel[m].min(1)):.2f}  10% {np.percentile(rel[m].min(1),10):.2f} 90% {np.percentile(rel[m].min(1),90):.2f}   abs median {np.median(D[m, k[m]]):.2f}  most common nearest landmark at S={lo[kk]:.0f} ({lms[kk]['lab']})")
