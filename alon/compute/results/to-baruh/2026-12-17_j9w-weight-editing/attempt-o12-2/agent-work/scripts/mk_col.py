"""Copy a network and add to 9.weight[a, h] for listed (a, h, delta) triples.
python mk_col.py IN.npz OUT.npz a h delta [a h delta ...]"""
import sys

import numpy as np

w = dict(np.load(sys.argv[1]))
args = sys.argv[3:]
for i in range(0, len(args), 3):
    a, h, dl = int(args[i]), int(args[i + 1]), float(args[i + 2])
    w["9.weight"][a, h] = np.float32(w["9.weight"][a, h] + np.float32(dl))
    print(f"9.weight[{a},{h}] -> {w['9.weight'][a, h]:.4f}")
for k in w:
    assert w[k].dtype == np.float32
np.savez(sys.argv[2], **w)
