"""Cache, for every valid row (4 recorded pictures) of calls 0-3, the exact step-2 network (work/try2.npz) outputs:
Q (12), hidden (512), Linear-7 pre-activations (512). Checks Q against the recorded Q for calls 2 and 3 (same network).
Writes work/analysis/pairs/cache_CALL.npz (rows, q, h, pre as float32).
Usage: python work/analysis/pairs/a05_cache.py"""
import numpy as np
import torch
from pairlib import load, step2, valid_rows, obs_for, features, HERE

w = step2()
W7 = torch.from_numpy(w["7.weight"])
b7 = torch.from_numpy(w["7.bias"])
W9 = torch.from_numpy(w["9.weight"])
b9 = torch.from_numpy(w["9.bias"])
for call in range(4):
    res, tr, z = load(call)
    rows = valid_rows(tr)
    qs, hs, ps = [], [], []
    for s in range(0, len(rows), 1024):
        r = rows[s:s + 1024]
        f = torch.from_numpy(features(w, obs_for(tr, r)))
        pre = f @ W7.T + b7
        h = torch.relu(pre)
        q = h @ W9.T + b9
        qs.append(q.numpy())
        hs.append(h.numpy())
        ps.append(pre.numpy())
    q, h, pre = np.concatenate(qs), np.concatenate(hs), np.concatenate(ps)
    msg = ""
    if call >= 2:
        dq = np.abs(q - tr["q"][rows]).max()
        agree = (q.argmax(1) == tr["q"][rows].argmax(1)).mean()
        msg = f"max |dQ| vs recorded {dq:.2e}, argmax agreement {agree:.4f}"
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", rows=rows, q=q.astype(np.float32), h=h.astype(np.float32),
                        pre=pre.astype(np.float32))
    print(f"call {call}: {len(tr['episode'])} rows, {len(rows)} valid. {msg}")
