"""Write candidate networks to work/analysis/stuck/cand_<NAME>.npz (copies of base.npz with the hand edit applied),
and verify each with the exact forward() on all replayable rows of call 0 (argmax changes vs base).
Usage: python work/analysis/stuck/make_cands.py NAME [NAME ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, base, forward_rows  # noqa: E402
from cands import CANDS  # noqa: E402

D = load(0)
w0 = base()
g0 = D["Q"].argmax(1)
for name in sys.argv[1:]:
    w = CANDS[name]({k: v.copy() for k, v in w0.items()})
    for k in w0:
        assert w[k].dtype == np.float32 and w[k].shape == w0[k].shape
        if k not in ("7.weight", "7.bias", "9.weight", "9.bias"):
            assert np.array_equal(w[k], w0[k]), k
    path = HERE / f"cand_{name}.npz"
    np.savez(path, **w)
    w2 = {k: v for k, v in np.load(path).items()}
    Q, _ = forward_rows(w2, D["tr"], D["rows"])
    g1 = Q.argmax(1)
    diffs = {k: [(tuple(int(t) for t in idx), float(w2[k][idx] - w0[k][idx])) for idx in zip(*np.nonzero(w2[k] != w0[k]))]
             for k in ("7.weight", "7.bias", "9.weight", "9.bias")}
    print(f"{path.name}: changed entries {diffs}; exact-forward greedy changes {int((g0 != g1).sum())} of {len(g0)}")
