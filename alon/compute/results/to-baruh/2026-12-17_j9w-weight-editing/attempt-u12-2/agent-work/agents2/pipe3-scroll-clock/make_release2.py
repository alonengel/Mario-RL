"""Check variant R2: the conv-semantics RELEASE2 detector ('4-tile pipe 9-90 px ahead', f2392, switched off by the static
pipe-at-face sum S3) in dead unit 3, rebuilt on top of the current network, pushing R+B.  Numbers as in
work/analysis1/conv-semantics.md edit 2 (weights +1 / -0.25 x3, bias -2, W9[R+B] = gain).  Usage: make_release2.py gain out"""
import sys

import numpy as np

from common import CUR, ME, load_w

gain = float(sys.argv[1])
out = sys.argv[2]
w = load_w(CUR)
D = 3
w["7.weight"][D, 2392] += np.float32(1.0)
for f in (2538, 2530, 1214):
    w["7.weight"][D, f] -= np.float32(0.25)
w["7.bias"][D] = np.float32(-2.0)
w["9.weight"][:, D] = 0.0
w["9.weight"][3, D] = np.float32(gain)
np.savez(ME / out, **{k: v.astype(np.float32) for k, v in w.items()})
print("wrote", ME / out)
