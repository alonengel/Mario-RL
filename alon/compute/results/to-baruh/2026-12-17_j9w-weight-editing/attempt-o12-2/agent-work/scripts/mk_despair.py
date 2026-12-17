"""From base.npz: add c to 9.weight[action, h] for the despair units, optional extra bias.
python mk_despair.py OUT.npz action c [bias_action bias_delta]"""
import sys

import numpy as np

DESPAIR = [349, 322, 432, 137, 379, 367]
w = dict(np.load("base.npz"))
a, c = int(sys.argv[2]), float(sys.argv[3])
for h in DESPAIR:
    w["9.weight"][a, h] = np.float32(w["9.weight"][a, h] + np.float32(c))
if len(sys.argv) > 5:
    b, dl = int(sys.argv[4]), float(sys.argv[5])
    w["9.bias"][b] = np.float32(w["9.bias"][b] + np.float32(dl))
for k in w:
    assert w[k].dtype == np.float32
np.savez(sys.argv[1], **w)
print("ok", a, c)
