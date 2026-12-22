import sys; sys.path.insert(0,"work")
from lib import *; import edits, sim
w0 = dict(np.load("base.npz"))
w1 = edits.e1_silent_default(w0)
for k in w0: assert w1[k].dtype == np.float32
sim.compare("000", w1)
