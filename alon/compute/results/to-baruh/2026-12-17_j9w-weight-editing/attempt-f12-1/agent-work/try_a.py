import numpy as np, sys
sys.path.insert(0,"work")
from sim9 import *
w = dict(np.load("base.npz")); W9 = w["9.weight"].copy(); b9 = w["9.bias"].copy()
T = load("000")
g, k, c = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
W = W9.copy()
W[2,349] += g
W[3,349] += g + k*c
W[3,463] -= k
q2, a2 = report(T, W, b9, "g=%.2f k=%.2f c=%.2f"%(g,k,c))
print(" arrivals at pipe 3 / static / climbs:")
for E,s0,s1 in [(3,70,80),(1,80,86),(13,76,84),(18,67,77),(24,83,93),(5,103,112),(22,139,150),(5,134,165),(24,180,208),(18,100,116),(17,300,322),(9,79,90),(20,104,112),(12,212,224),(26,177,190),(2,296,308)]:
    seq(T, a2, E, s0, s1)
