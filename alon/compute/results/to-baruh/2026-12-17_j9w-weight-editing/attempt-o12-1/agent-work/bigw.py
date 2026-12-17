import numpy as np, sys
sys.path.insert(0, "work")
from common import *

U = [322, 349, 432, 379, 367]
w = dict(np.load("base.npz"))
row = w["7.weight"][U].sum(0)
Fmax = np.zeros(3136)
for call in ("000", "001", "002"):
    F = np.load(f"work/F_{call}.npy")
    Fmax = np.maximum(Fmax, F.max(0))
dead = Fmax == 0
print("conv features never active:", int(dead.sum()), "of 3136")
print("summed row: l2 over dead features", float(np.sqrt((row[dead] ** 2).sum())), " over live features", float(np.sqrt((row[~dead] ** 2).sum())))
print("max |w| dead", float(np.abs(row[dead]).max()), " live", float(np.abs(row[~dead]).max()))
print("whole W7: max |w| on dead features", float(np.abs(w["7.weight"][:, dead]).max()), " on live", float(np.abs(w["7.weight"][:, ~dead]).max()))
np.save("work/conv_dead.npy", dead)
