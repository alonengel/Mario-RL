"""Cache for calls 0-5 (valid rows only): try4 pre-activations of all 512 Linear-7 units, and exact Q of try3, try4 and
of the network that played the call. Conv features are computed once per chunk (protected arrays are identical in all
networks), then Linear 7 / Linear 9 of each network are applied with torch float32 exactly as in mario_tool.forward.
Checks: Q of the network that played the call vs the recorded q (max abs diff, argmax agreement); for call 5, try4
hidden vs the recorded hidden (float16); the reconstruction "try4 Q minus both step-4 edit terms == try3 Q".
Usage: python work/analysis/critic3/q01_cache.py [CALL ...]"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from q00_lib import HERE, load_call, valid_rows, obs_for, features, nets, CALL_NET

torch.set_num_threads(4)
W = nets()
calls = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4, 5]
for call in calls:
    res, tr = load_call(call)
    rows = valid_rows(tr)
    out = {"rows": rows}
    pre4, qs = [], {n: [] for n in ("try3", "try4", "play")}
    for s in range(0, len(rows), 2000):
        obs = obs_for(tr, rows[s:s + 2000])
        f = torch.from_numpy(features(W["base"], obs))
        with torch.no_grad():
            for name in ("try3", "try4", "play"):
                w = W[CALL_NET[call]] if name == "play" else W[name]
                pre = F.linear(f, torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"]))
                q = F.linear(F.relu(pre), torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"]))
                qs[name].append(q.numpy().astype(np.float32))
                if name == "try4":
                    pre4.append(pre.numpy().astype(np.float32))
    out["pre4"] = np.concatenate(pre4)
    for name in ("try3", "try4"):
        out[f"Q_{name}"] = np.concatenate(qs[name])
    qn = np.concatenate(qs["play"])
    qrec = tr["q"][rows]
    print(f"call {call} ({CALL_NET[call]}): {len(rows)} valid of {len(tr['episode'])} rows; max|Q-recorded| "
          f"{np.abs(qn - qrec).max():.2e}; argmax agreement {(qn.argmax(1) == qrec.argmax(1)).mean():.5f}")
    if call == 5:
        hrec = tr["hidden"][rows].astype(np.float32)
        h4 = np.maximum(out["pre4"], 0)
        print(f"   hidden check (try4 vs recorded float16): max abs diff {np.abs(h4 - hrec).max():.3f}")
    # reconstruction check: try4 minus the step-4 units == try3
    w4 = W["try4"]
    h = np.maximum(out["pre4"].astype(np.float64), 0)
    W9 = w4["9.weight"].astype(np.float64)
    h3 = h.copy()
    h3[:, [5, 6, 12]] = 0.0
    q3r = h3 @ W9.T + w4["9.bias"].astype(np.float64)
    print(f"   try3 rebuilt from try4 pre-activations (units 5, 6, 12 off): max |dQ| vs exact "
          f"{np.abs(q3r - out['Q_try3']).max():.2e}; units 5/6/12 max pre under try4: "
          f"{out['pre4'][:, 5].max():.2f} / {out['pre4'][:, 6].max():.2f} / {out['pre4'][:, 12].max():.2f}")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", **out)
