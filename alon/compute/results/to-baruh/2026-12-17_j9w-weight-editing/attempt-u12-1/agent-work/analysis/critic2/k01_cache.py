"""Cache for calls 0-4 (valid rows only): try3 pre-activations of all 512 Linear-7 units, and exact Q of try2, try3 and
of the network that played the call. Conv features are computed once (protected arrays are identical in all networks),
then Linear 7 / Linear 9 of each network are applied with torch float32 exactly as in mario_tool.forward.
Check: Q of the network that played the call vs the recorded q (max abs diff, argmax agreement) and, for call 4,
try3 hidden vs the recorded hidden (float16).
Usage: python work/analysis/critic2/k01_cache.py [CALL ...]"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from k00_lib import HERE, load_call, valid_rows, obs_for, features, nets, CALL_NET

torch.set_num_threads(4)
W = nets()
calls = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
for call in calls:
    res, tr = load_call(call)
    rows = valid_rows(tr)
    out = {"rows": rows}
    pre3, qs = [], {n: [] for n in ("try2", "try3", "play")}
    for s in range(0, len(rows), 2000):
        obs = obs_for(tr, rows[s:s + 2000])
        f = torch.from_numpy(features(W["base"], obs))
        with torch.no_grad():
            for name in ("try2", "try3", "play"):
                w = W[CALL_NET[call]] if name == "play" else W[name]
                pre = F.linear(f, torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"]))
                q = F.linear(F.relu(pre), torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"]))
                qs[name].append(q.numpy().astype(np.float32))
                if name == "try3":
                    pre3.append(pre.numpy().astype(np.float32))
    out["pre3"] = np.concatenate(pre3)
    for name in ("try2", "try3"):
        out[f"Q_{name}"] = np.concatenate(qs[name])
    qn = np.concatenate(qs["play"])
    qrec = tr["q"][rows]
    print(f"call {call} ({CALL_NET[call]}): {len(rows)} valid of {len(tr['episode'])} rows; max|Q-recorded| "
          f"{np.abs(qn - qrec).max():.2e}; argmax agreement {(qn.argmax(1) == qrec.argmax(1)).mean():.5f}")
    if call == 4:
        hrec = tr["hidden"][rows].astype(np.float32)
        h3 = np.maximum(out["pre3"], 0)
        print(f"   hidden check (try3 vs recorded float16): max abs diff {np.abs(h3 - hrec).max():.3f}")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", **out)
