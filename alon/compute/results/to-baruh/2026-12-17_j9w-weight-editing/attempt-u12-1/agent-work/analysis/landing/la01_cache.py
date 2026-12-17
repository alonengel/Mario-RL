"""Cache for calls 0-4 (valid rows only = rows whose 4 pictures are recorded).
Writes per call:
  feat_CALL.npy   float32 (n, 3136) conv features (protected layers are identical in all networks)
  cache_CALL.npz  rows, pre3 (try3 Linear-7 pre-activations, all 512 units, float32), Q3 (try3 Q), Qrec (Q of the network
                  that played the call, recomputed) - with an exactness check against the recorded q.
Linear 7 / Linear 9 are applied with torch float32 exactly as in mario_tool.forward.
Usage: python work/analysis/landing/la01_cache.py [CALL ...]"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from lalib import HERE, load_call, valid_rows, obs_for, features, nets, CALL_NET, CALLS

torch.set_num_threads(8)
W = nets()
calls = [int(a) for a in sys.argv[1:]] or list(CALLS)
for call in calls:
    res, tr = load_call(call)
    rows = valid_rows(tr)
    obs = obs_for(tr, rows)
    f = features(W["base"], obs).astype(np.float32)
    np.save(HERE / f"feat_{call:03d}.npy", f)
    ft = torch.from_numpy(f)
    out = {"rows": rows}
    with torch.no_grad():
        for name in ("try3", CALL_NET[call]):
            w = W[name]
            pre = F.linear(ft, torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"]))
            q = F.linear(F.relu(pre), torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"]))
            if name == "try3":
                out["pre3"] = pre.numpy().astype(np.float32)
                out["Q3"] = q.numpy().astype(np.float32)
            if name == CALL_NET[call]:
                out["Qrec"] = q.numpy().astype(np.float32)
    qrec = tr["q"][rows]
    print(f"call {call}: {len(rows)} valid of {len(tr['episode'])} rows; network {CALL_NET[call]}: max|Q-recorded| "
          f"{np.abs(out['Qrec'] - qrec).max():.2e}; argmax agreement {(out['Qrec'].argmax(1) == qrec.argmax(1)).mean():.5f}")
    if CALL_NET[call] == "try3":
        h3 = np.maximum(out["pre3"], 0)
        hrec = tr["hidden"][rows].astype(np.float32)
        print(f"   hidden check (try3 vs recorded float16): max abs diff {np.abs(h3 - hrec).max():.3f}")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", **out)
# dead-unit check for the reserved units 3, 5, 6 (and the used copy units) under try3
for call in calls:
    c = np.load(HERE / f"cache_{call:03d}.npz")
    pre = c["pre3"]
    print(f"call {call}: max pre of units 3/5/6: {pre[:, 3].max():.3f} / {pre[:, 5].max():.3f} / {pre[:, 6].max():.3f}; "
          f"copy units 0/1/2/4/7/10 active rows: " + " ".join(str(int((pre[:, u] > 0).sum())) for u in (0, 1, 2, 4, 7, 10)))
