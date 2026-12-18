import sys; sys.path.insert(0,'work')
from edits import *
w = load("log/steps/03/network.npz")
w = circuit_doom_press(w, spare=109, theta=38.0, slope=1.5, srcs=(122, 432))
save(w, "work/try4.npz")
