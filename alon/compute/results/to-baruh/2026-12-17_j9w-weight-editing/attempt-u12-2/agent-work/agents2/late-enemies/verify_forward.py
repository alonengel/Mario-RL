"""Check key states with mario_tool.forward() (exact computation, rebuilt 4-frame inputs from the trace pictures) for the
current network and an edited network. python verify_forward.py EDIT.npz"""
import sys

import numpy as np
import torch

from common import CUR, NAMES, ROOT, load_net, trace

sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402  (forward() only; allowed for analysis)

KEY = [(1, 2, s) for s in (203, 204, 205, 206, 207)] + [(2, 20, s) for s in (207, 208, 209, 210)] + \
      [(1, 26, s) for s in (228, 229, 230)] + [(1, 28, s) for s in (203, 204, 205, 206, 207, 208)] + \
      [(0, 2, s) for s in (383, 384, 385, 386, 387, 388, 416, 417)] + \
      [(2, 20, s) for s in (196, 197, 198, 199)] + [(1, 22, s) for s in (204, 205)] + [(0, 23, 45), (0, 22, 57), (0, 2, 69)]
ref = {k: torch.from_numpy(v.copy()) for k, v in load_net(CUR).items()}
new = {k: torch.from_numpy(v.copy()) for k, v in load_net(sys.argv[1]).items()}
for call, ep, st in KEY:
    t = trace(call)
    i = np.flatnonzero((t["episode"] == ep) & (t["step"] == st))[0]
    stack = torch.from_numpy(t["picture"][t["idx"][i]][None].copy())
    with torch.no_grad():
        q0, _ = forward(ref, stack)
        q1, h1 = forward(new, stack)
    q0, q1 = q0[0].numpy(), q1[0].numpy()
    rec = t["q"][i] if call == 2 else None
    s1 = np.sort(q1)[::-1]
    print(f"c{call} e{ep:2d} s{st:4d} x{t['x_before'][i]:5d} exact={bool(t['exact'][i])} | current {NAMES[q0.argmax()]:6s} -> edited "
          f"{NAMES[q1.argmax()]:6s} (margin {s1[0] - s1[1]:.2f}) | unit246 {h1[0, 246].item():.2f}"
          + (f" | recorded-vs-forward max|dq| {np.abs(rec - q0).max():.1e}" if rec is not None else ""))
