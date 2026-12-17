"""Build the proposed edits from base.npz (not scored here; for the lead).
E2 (recommended): 9.weight[[1,2,3,4], 349] += 0.04 ; 9.weight[[1,2,3,4], 322] += 0.04
E1 (reference only, not recommended): 9.bias[[1,2,3,4]] += 1.0"""
import numpy as np
from common import ROOT

base = dict(np.load(ROOT / "base.npz"))
out = ROOT / "work" / "agents" / "action-prior"

w = {k: v.copy() for k, v in base.items()}
for h in (349, 322):
    w["9.weight"][[1, 2, 3, 4], h] += np.float32(0.04)
np.savez(out / "E2_gated_right.npz", **w)

w1 = {k: v.copy() for k, v in base.items()}
w1["9.bias"][[1, 2, 3, 4]] += np.float32(1.0)
np.savez(out / "E1_global_right_bias.npz", **w1)

for name in ("E2_gated_right.npz", "E1_global_right_bias.npz"):
    z = dict(np.load(out / name))
    diffs = {k: int((z[k] != base[k]).sum()) for k in base}
    print(name, {k: v for k, v in diffs.items() if v}, "dtypes ok:", all(z[k].dtype == np.float32 for k in z),
          "L1:", float(sum(np.abs(z[k].astype(np.float64) - base[k]).sum() for k in base)))
