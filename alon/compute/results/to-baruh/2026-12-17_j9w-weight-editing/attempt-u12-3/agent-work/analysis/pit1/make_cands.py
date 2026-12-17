"""Write the proposed candidate networks (on top of work/try1.npz = call 001) into this folder, with checks:
float32, shapes unchanged, protected layers identical to base.npz, only the listed 9.weight entries differ from try1.
  cand_P1_edgepress.npz  : W9[4,382] += 1.00, W9[7,432] -= 0.15
  cand_P2_runin.npz      : W9[3,432] += 0.20
  cand_P1P2.npz          : both
python work/analysis/pit1/make_cands.py"""
import numpy as np

from pitcommon import HERE, ROOT, load_weights

base = load_weights(ROOT / "base.npz")
try1 = load_weights(ROOT / "work" / "try1.npz")
EDITS = {
    "cand_P1_edgepress.npz": [(4, 382, 1.00), (7, 432, -0.15)],
    "cand_P2_runin.npz": [(3, 432, 0.20)],
    "cand_P1P2.npz": [(4, 382, 1.00), (7, 432, -0.15), (3, 432, 0.20)],
}
for name, ed in EDITS.items():
    w = {k: v.copy() for k, v in try1.items()}
    for a, u, d in ed:
        w["9.weight"][a, u] = np.float32(w["9.weight"][a, u] + np.float32(d))
    for k in base:
        assert w[k].dtype == np.float32 and w[k].shape == base[k].shape, k
        if k not in ("7.weight", "7.bias", "9.weight", "9.bias"):
            assert w[k].tobytes() == base[k].tobytes(), k
    diff = np.argwhere(w["9.weight"] != try1["9.weight"])
    assert sorted(map(tuple, diff.tolist())) == sorted((a, u) for a, u, _ in ed), diff
    for k in ("7.weight", "7.bias", "9.bias"):
        assert (w[k] == try1[k]).all()
    np.savez(HERE / name, **w)
    vs_base = {k: int((w[k] != base[k]).sum()) for k in ("7.weight", "7.bias", "9.weight", "9.bias") if (w[k] != base[k]).any()}
    print(name, "changed vs try1:", [(a, u, float(try1["9.weight"][a, u]), float(w["9.weight"][a, u])) for a, u, _ in ed],
          "| entries changed vs base:", vs_base)
