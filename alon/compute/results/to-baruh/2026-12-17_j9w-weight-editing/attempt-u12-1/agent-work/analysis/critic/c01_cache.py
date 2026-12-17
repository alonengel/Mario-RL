"""Cache for calls 0-3 (valid rows only): try2 pre-activations of all 512 units, and exact Q of base, try1, try2, try3a.
Conv features are computed once (protected arrays are identical in all networks), then Linear 7 / Linear 9 of each
network are applied with torch float32 exactly as in mario_tool.forward.
Check: Q of the network that played the call vs the recorded q (max abs diff, argmax agreement).
Usage: python work/analysis/critic/c01_cache.py [CALL ...]"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from crlib import HERE, load_call, valid_rows, obs_for, features, nets, CALL_NET

torch.set_num_threads(4)
W = nets()
calls = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3]
for call in calls:
    res, tr = load_call(call)
    rows = valid_rows(tr)
    obs = obs_for(tr, rows)
    f = torch.from_numpy(features(W["base"], obs))
    out = {"rows": rows}
    with torch.no_grad():
        for name, w in W.items():
            pre = F.linear(f, torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"]))
            q = F.linear(F.relu(pre), torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"]))
            out[f"Q_{name}"] = q.numpy().astype(np.float32)
            if name == "try2":
                out["pre2"] = pre.numpy().astype(np.float32)
    qrec = tr["q"][rows]
    qn = out[f"Q_{CALL_NET[call]}"]
    print(f"call {call}: {len(rows)} valid of {len(tr['episode'])} rows; max|Q-recorded| "
          f"{np.abs(qn - qrec).max():.2e}; argmax agreement {(qn.argmax(1) == qrec.argmax(1)).mean():.5f}")
    hrec = tr["hidden"][rows].astype(np.float32)
    if CALL_NET[call] == "try2":
        h2 = np.maximum(out["pre2"], 0)
        print(f"   hidden check (try2 vs recorded float16): max abs diff {np.abs(h2 - hrec).max():.3f}")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", **out)
