"""Check an edited network with mario_tool.forward() (exact computation) on key recorded states.
python verify_forward.py EDIT.npz"""
import sys

import numpy as np
import torch

from common import ROOT, SHORT, trace

sys.path.insert(0, str(ROOT))
from mario_tool import forward, read_npz  # noqa: E402  (forward() only, allowed for analysis)

edit = read_npz(sys.argv[1])
ref = read_npz(ROOT / "log" / "steps" / "02" / "network.npz")
KEY = [(2, 8, 139), (2, 8, 140), (1, 18, 175), (1, 22, 201), (1, 22, 202), (1, 22, 204), (1, 10, 199), (1, 10, 200),
       (0, 17, 368), (0, 17, 369), (0, 17, 370), (0, 17, 343), (0, 17, 344), (0, 17, 345), (2, 20, 194), (2, 20, 195),
       (1, 2, 193), (1, 26, 217), (0, 28, 52), (0, 19, 21), (0, 20, 36), (1, 10, 167), (1, 10, 168)]
tw = {k: torch.from_numpy(v.copy()) for k, v in edit.items()}
tr = {k: torch.from_numpy(v.copy()) for k, v in ref.items()}
for c, e, s in KEY:
    t = trace(c)
    cache = np.load(ROOT / "work" / "cache" / ("feat%03d.npz" % c))
    i = np.flatnonzero((t["episode"] == e) & (t["step"] == s))[0]
    x = torch.from_numpy(t["picture"][cache["idx"][i]][None])
    with torch.no_grad():
        q1, h1 = forward(tw, x)
        q0, h0 = forward(tr, x)
    q1, q0 = q1[0].numpy(), q0[0].numpy()
    print(f"c{c}e{e:02d}s{s} x {t['x_before'][i]}: s2 {SHORT[q0.argmax()]:3s} -> edit {SHORT[q1.argmax()]:3s}  unit401 {h1[0, 401].item():5.2f}"
          f"  new gap {np.sort(q1)[-1] - np.sort(q1)[-2]:.2f}  exact={bool(cache['exact'][i])}")
