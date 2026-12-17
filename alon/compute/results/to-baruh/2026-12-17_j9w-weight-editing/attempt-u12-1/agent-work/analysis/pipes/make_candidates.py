"""Write the candidate networks of the pipes analysis as full weight files (float32) in this folder.
Usage: python make_candidates.py
  cand_C1_thr153_T12_d035.npz : dead unit 0 := relu(pre153 - 12); 9.weight[:,0] = 0 except 9.weight[4,0] = 0.35
  cand_C1b_thr153_T12_d030.npz: same with 0.30
  cand_C2_u153_rab_010.npz    : 9.weight[4,153] += 0.10
Prints the edit sizes (changed entries and L2 per array, like mario_tool's diff)."""
import numpy as np
from common import base, HERE
import candidates

out = {"cand_C1_thr153_T12_d035.npz": "thr153_T12_d035",
       "cand_C1b_thr153_T12_d030.npz": "thr153_T12_d030",
       "cand_C2_u153_rab_010.npz": "u153_rab_010"}
w0 = base()
for fn, name in out.items():
    w1 = candidates.CANDS[name][1](base())
    for k in w0:
        assert w1[k].dtype == np.float32 and w1[k].shape == w0[k].shape
        if k not in ("7.weight", "7.bias", "9.weight", "9.bias"):
            assert w1[k].tobytes() == w0[k].tobytes()
    np.savez(HERE / fn, **w1)
    parts = []
    for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
        d = w1[k].astype(np.float64) - w0[k]
        nz = int((d != 0).sum())
        if nz:
            parts.append(f"{k}: {nz} changed, L2 {np.sqrt((d * d).sum()):.3f}")
    print(f"{fn} ({name}): " + "; ".join(parts))
