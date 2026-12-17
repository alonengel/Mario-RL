"""Consistency check for a candidate: exact forward() Q vs. the fast path (step-2 cache + the candidate's changed hidden
units, computed from the step-2 pre-activations of the source units), on every valid row of calls 0-3.
Also re-checks the file: float32, finite, protected arrays bit-identical to base, differences vs try2.
Usage: python work/analysis/lateleft/ll28_check.py CAND.npz"""
import sys
import numpy as np
import torch
from lllib import load, ROOT
from util import stack_index
import mario_tool  # noqa: E402  (only forward() is used; importable after util put the packet folder on sys.path)

cand = {k: v for k, v in np.load(sys.argv[1]).items()}
t2 = dict(np.load(ROOT / "work" / "try2.npz"))
base = dict(np.load(ROOT / "base.npz"))
assert set(cand) == set(base)
for k in base:
    assert cand[k].dtype == np.float32 and cand[k].shape == base[k].shape and np.isfinite(cand[k]).all()
    if k[0] in "024":
        assert cand[k].tobytes() == base[k].tobytes(), k
rows_changed = np.flatnonzero((cand["7.weight"] != t2["7.weight"]).any(1) | (cand["7.bias"] != t2["7.bias"]))
cols_changed = np.flatnonzero((cand["9.weight"] != t2["9.weight"]).any(0))
print("file ok; 7.* rows changed vs try2:", rows_changed.tolist(), "; 9.weight columns changed:", cols_changed.tolist(),
      "; 9.bias changed:", bool((cand["9.bias"] != t2["9.bias"]).any()))
# map each changed 7-row to a source unit (identical weight row among live units)
src = {}
for d_ in rows_changed:
    m = np.flatnonzero((t2["7.weight"] == cand["7.weight"][d_]).all(1))
    m = [u for u in m if u != d_]
    src[int(d_)] = (int(m[0]), float(cand["7.bias"][d_] - t2["7.bias"][m[0]]))
print("copies (dst: (src, bias shift)):", src)
w = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in cand.items()}
W9c, W9t = cand["9.weight"].astype(np.float64), t2["9.weight"].astype(np.float64)
for call in (0, 1, 2, 3):
    d = load(call)
    tr, rows, pre, q2 = d["tr"], d["rows"], d["pre"].astype(np.float64), d["q2"].astype(np.float64)
    h = np.maximum(pre, 0)
    for dst, (s, sh) in src.items():
        h[:, dst] = np.maximum(pre[:, s] + sh, 0)
    hc = h
    fast = q2 + (np.maximum(pre, 0) @ (W9c - W9t).T)  # column changes on unchanged units
    for dst in src:
        fast += np.outer(hc[:, dst] - np.maximum(pre[:, dst], 0), W9c[:, dst])
    idx = stack_index(tr)
    qs = []
    with torch.no_grad():
        for s0 in range(0, len(rows), 1024):
            r = rows[s0:s0 + 1024]
            q, _ = mario_tool.forward(w, torch.from_numpy(np.ascontiguousarray(tr["picture"][idx[r]])))
            qs.append(q.numpy())
    qe = np.concatenate(qs)
    print(f"call {call}: max |Q exact - fast| {np.abs(qe - fast).max():.2e}; argmax agreement "
          f"{(qe.argmax(1) == fast.argmax(1)).mean() * 100:.2f}%; new units max activation "
          + ", ".join(f"u{dst} {hc[:, dst].max():.2f}" for dst in src))
