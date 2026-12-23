import sys, numpy as np
sys.path.insert(0, "work")
from route import *
S, C, X, EP = load_frames([0, 1])
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def group(a, b): 
    m = (S >= a) & (S < b); return C[m], S[m], EP[m]
print("scenes one scenery period (768 px) apart: code distance between them vs spread inside each")
for a in (12, 24, 36, 60, 100, 150, 200, 250, 300, 350, 400, 450, 500):
    c1, s1, e1 = group(a, a + 4); c2, s2, e2 = group(a + 768, a + 772)
    if len(c1) == 0 or len(c2) == 0: continue
    m1, m2 = c1.mean(0), c2.mean(0)
    w1 = np.sqrt(((c1 - m1) ** 2).sum(1)).mean(); w2 = np.sqrt(((c2 - m2) ** 2).sum(1)).mean()
    d = m2 - m1
    top = np.argsort(-np.abs(d))[:6]
    print(f"  S {a:4d} vs {a+768:4d}: n {len(c1):3d}/{len(c2):4d}  between {np.linalg.norm(d):.2f}  within {w1:.2f}/{w2:.2f}  largest differences: " + ", ".join(f"c{i}:{d[i]:+.2f}" for i in top))
