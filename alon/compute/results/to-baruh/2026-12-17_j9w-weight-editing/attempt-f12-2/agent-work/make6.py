import sys; sys.path.insert(0,'work')
from edits import *
w = load("log/steps/05/network.npz")
w, kinks = circuit_unnoticed2(w, spares=(7, 96, 276, 150), points=((35, 0), (38, 3), (52, 3), (56, 0)), srcs=(122, 432))
save(w, "work/try6.npz")
print(kinks)
