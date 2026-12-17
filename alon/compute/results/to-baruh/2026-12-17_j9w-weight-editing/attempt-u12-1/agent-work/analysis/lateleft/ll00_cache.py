"""Exact step-2 (work/try2.npz) pre-activations of all 512 Linear-7 units and Q for every valid row of calls 0-3.
Writes work/analysis/lateleft/cache_CCC.npz with: rows (trace row index), pre (n,512) float32, q2 (n,12) float32.
Checks: call 2 recorded q vs recomputed (same network); call 3 recorded q vs recomputed with left bias -5.
Usage: python work/analysis/lateleft/ll00_cache.py [CALL ...]"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from util import load_call, valid_rows, stack_index, load_weights  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
torch.set_num_threads(4)

w = load_weights(ROOT / "work" / "try2.npz")
tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}
calls = [int(c) for c in sys.argv[1:]] or [0, 1, 2, 3]
for call in calls:
    res, tr = load_call(call)
    rows = valid_rows(tr)
    idx = stack_index(tr)
    pre_all, q_all = [], []
    with torch.no_grad():
        for s in range(0, len(rows), 1024):
            r = rows[s:s + 1024]
            obs = tr["picture"][idx[r]]
            x = torch.from_numpy(np.ascontiguousarray(obs)).float().div_(255.0)
            x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
            x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
            x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
            pre = F.linear(x, tw["7.weight"], tw["7.bias"])
            q = F.linear(F.relu(pre), tw["9.weight"], tw["9.bias"])
            pre_all.append(pre.numpy())
            q_all.append(q.numpy())
    pre = np.concatenate(pre_all).astype(np.float32)
    q2 = np.concatenate(q_all).astype(np.float32)
    rec = tr["q"][rows].astype(np.float64)
    if call == 3:
        rec = rec.copy()
        rec[:, 6:10] += 5.0
    if call in (2, 3):
        d = np.abs(q2 - rec).max()
        agree = (q2.argmax(1) == rec.argmax(1)).mean()
        print(f"call {call}: exactness vs recording (step-2 network{' + 5 on left' if call == 3 else ''}): "
              f"max |dQ| {d:.2e}, argmax agreement {agree * 100:.2f}%")
    hid = tr["hidden"][rows].astype(np.float32)
    if call == 2:
        print(f"  hidden max |d| {np.abs(np.maximum(pre, 0) - hid).max():.3f} (float16 recording)")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", rows=rows, pre=pre, q2=q2)
    print(f"call {call}: {len(tr['episode'])} rows, {len(rows)} valid; cache written")
