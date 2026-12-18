import sys; sys.path.insert(0,'work')
from edits import *
w = load("log/steps/01/network.npz")
w = circuit_doom(w, spares=(149, 16), theta=14.0, c=8.0, X=12.0, delta=-3.7, srcs=(122, 432))
save(w, "work/try2.npz")
b = load()
for k in w:
    d = (w[k] != b[k]).sum()
    if d: print(k, "changed entries vs base:", int(d))
