"""EDIT A' (thresholded 'deep stuck at a pipe' -> R+A+B unit), built in dead hidden unit NEW.
  W7[NEW,:] = W7[349,:]                (copy of the stuck-near-pipe detector)
  b7[NEW]   = b7[349] - T              (fires only when unit 349 > T)
  W9[:,NEW] = 0, W9[R+A+B,NEW] = K     (adds K*(h349 - T) to Q[R+A+B] in deep-stuck states only)
python make_editA2.py T K OUT.npz [NEW] [SRC.npz]"""
import sys

import numpy as np

from common import ROOT

T, K, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
new = int(sys.argv[4]) if len(sys.argv) > 4 else 177
src = sys.argv[5] if len(sys.argv) > 5 else ROOT / "base.npz"
w = dict(np.load(src))
W7, b7, W9 = w["7.weight"].copy(), w["7.bias"].copy(), w["9.weight"].copy()
print(f"new unit {new}: old b7 {b7[new]:.4f}, |W7| {np.linalg.norm(W7[new]):.3f}, W9 col {np.round(W9[:, new], 3)}")
W7[new] = W7[349]
b7[new] = np.float32(b7[349] - T)
W9[:, new] = 0.0
W9[4, new] = np.float32(K)
print(f"  -> b7 {b7[new]:.4f}, |W7| {np.linalg.norm(W7[new]):.3f}, W9[R+A+B] {W9[4, new]:.3f}")
w["7.weight"], w["7.bias"], w["9.weight"] = W7.astype(np.float32), b7.astype(np.float32), W9.astype(np.float32)
np.savez(out, **w)
print("saved", out)
