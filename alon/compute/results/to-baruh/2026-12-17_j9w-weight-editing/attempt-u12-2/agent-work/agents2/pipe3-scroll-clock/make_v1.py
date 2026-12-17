"""Build the hand-designed check variant V1 on top of the current network (log/steps/02/network.npz):
a release unit in a dead hidden unit D that copies the pre-activation of the stuck unit 349 (Mario low near a tall pipe
face), minus kappa times a 'pipe sharp at the face position' sum of six conv features, thresholded at theta, and pushes
R+B.  Usage: make_v1.py D kappa theta gain out.npz"""
import sys

import numpy as np

from common import CUR, ME, load_w, load_call, pre_act

D, kappa, theta, gain = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
out = sys.argv[5]
STAT = [2538, 2530, 1214, 2539, 2531, 1215]
w = load_w(CUR)
# D must be dead in every trace under the current net
for c in (0, 1, 2):
    z = pre_act({"7.weight": w["7.weight"][D:D + 1], "7.bias": w["7.bias"][D:D + 1]}, load_call(c)["feat"])
    assert z.max() < 0, (c, z.max())
w["7.weight"][D, :] = w["7.weight"][349, :]
w["7.weight"][D, STAT] -= np.float32(kappa)
w["7.bias"][D] = np.float32(w["7.bias"][349] - theta)
w["9.weight"][:, D] = 0.0
w["9.weight"][3, D] = np.float32(gain)  # action 3 = R+B
for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
    w[k] = w[k].astype(np.float32)
np.savez(ME / out, **w)
print("wrote", ME / out)
