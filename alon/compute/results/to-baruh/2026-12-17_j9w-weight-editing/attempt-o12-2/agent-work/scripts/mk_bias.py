"""Make a copy of a network with 9.bias[a] += delta.  python mk_bias.py IN.npz OUT.npz a delta [a delta ...]"""
import sys

import numpy as np

w = dict(np.load(sys.argv[1]))
args = sys.argv[3:]
for i in range(0, len(args), 2):
    a, dl = int(args[i]), float(args[i + 1])
    w["9.bias"][a] = np.float32(w["9.bias"][a] + np.float32(dl))
for k in w:
    assert w[k].dtype == np.float32
np.savez(sys.argv[2], **w)
print("9.bias now:", np.round(w["9.bias"], 4))
