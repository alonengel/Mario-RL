"""Write the exploratory candidate networks (NOT recommended as steps; see REPORT.md 4.4) for optional scoring:
  work/analysis/enemies/cand_u89_015.npz : 9.weight[[2,4,5,7,9], 89] -= 0.15
  work/analysis/enemies/cand_u89_030.npz : 9.weight[[2,4,5,7,9], 89] -= 0.30
Checks: float32, same arrays, only those 5 entries differ from base.npz.
Usage: python work/analysis/enemies/make_candidates.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import base  # noqa: E402

b = base()
for name, d in (("cand_u89_015", 0.15), ("cand_u89_030", 0.30)):
    w = {k: v.copy() for k, v in b.items()}
    w["9.weight"][[2, 4, 5, 7, 9], 89] -= np.float32(d)
    assert all(w[k].dtype == np.float32 for k in w)
    diff = {k: int((w[k] != b[k]).sum()) for k in w}
    assert sum(diff.values()) == 5 and diff["9.weight"] == 5, diff
    np.savez(HERE / f"{name}.npz", **w)
    print(name, "changed entries:", {k: v for k, v in diff.items() if v},
          "new values:", np.round(w["9.weight"][[2, 4, 5, 7, 9], 89], 4))
