"""Verify an edited npz with mario_tool.forward() (allowed: forward only) on selected recorded states.
python verify_forward.py EDIT.npz"""
import sys

import numpy as np
import torch

from common import ROOT, SHORT

sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402  (forward() only, no playing)

t = np.load(ROOT / "log/calls/000/trace.npz")
cache = np.load(ROOT / "work/cache/feat000.npz")
idx = cache["idx"]
ep, step, x, pic = t["episode"], t["step"], t["x_before"], t["picture"]
w_e = {k: torch.from_numpy(v.copy()) for k, v in np.load(sys.argv[1]).items()}
w_b = {k: torch.from_numpy(v.copy()) for k, v in np.load(ROOT / "base.npz").items()}
for k, v in w_e.items():
    assert v.dtype == torch.float32, (k, v.dtype)
picks = [(20, 122), (20, 124), (21, 126), (24, 222), (24, 1999), (5, 290), (17, 251), (2, 320), (9, 110), (26, 225), (0, 45)]
rows = [np.flatnonzero((ep == e) & (step == s))[0] for e, s in picks]
b = torch.from_numpy(pic[idx[rows]])
with torch.no_grad():
    qb, _ = forward(w_b, b)
    qe, he = forward(w_e, b)
for k, (e, s) in enumerate(picks):
    print(f"ep {e:2d} step {s:4d} x {x[rows[k]]:5d}: base {SHORT[int(qb[k].argmax())]:>4s} (max {qb[k].max():7.2f}) -> edit {SHORT[int(qe[k].argmax())]:>4s} "
          f"(max {qe[k].max():7.2f}); new unit 177 act {he[k, 177]:.2f}")
