import numpy as np, sys
sys.path.insert(0,"work")
from sim9 import *
w = dict(np.load("base.npz")); W9 = w["9.weight"].copy(); b9 = w["9.bias"].copy()
T = load("000")
g, k, c = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
W = W9.copy()
for a_, sgn in ((3,+1),(4,+1),(2,-1)):
    W[a_,349] += g + sgn*(k/2)*c
    W[a_,463] -= sgn*(k/2)
q2, a2, a0 = report(T, W, b9, W9, b9, "g=%.2f k=%.2f c=%.2f"%(g,k,c))
if len(sys.argv) > 4:
    for E,s0,s1 in SEQS: seq(T, a2, E, s0, s1)
