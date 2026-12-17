"""Exact step-4 (work/try4.npz) pre-activations of Linear 7 (all 512 units) and Q on every recorded observation of calls
0-5 whose 4 pictures are all recorded. Writes work/analysis/gap23b/cache4_CALL.npz: rows, pre (float32, n x 512),
q (float32, n x 12). Checks: call 5 q against the recorded q (same network), q from pre against mario_tool.forward on
a sample, and that the reserved dead units 14 and 16 are dead (pre < 0) in every recorded observation.
Usage: python work/analysis/gap23b/gb02_cache.py"""
import numpy as np
from gblib import load, HERE, W4, valid_rows, obs_for, features, qh, CALLS

w = W4()
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
for call in CALLS:
    res, tr, z = load(call)
    rows = valid_rows(tr)
    pre = np.empty((len(rows), 512), np.float32)
    q = np.empty((len(rows), 12), np.float32)
    for s in range(0, len(rows), 2048):
        r = rows[s:s + 2048]
        f = features(w, obs_for(tr, r))
        p = f @ W7.T + b7
        pre[s:s + len(r)] = p
        q[s:s + len(r)] = np.maximum(p, 0) @ W9.T + b9
    qf, hf = qh(w, obs_for(tr, rows[:300]))
    msg = f"call {call}: {len(rows)} valid rows of {len(tr['episode'])}; max |q(pre) - forward| on 300 rows {np.abs(qf - q[:300]).max():.2e}"
    if call == 5:
        d = np.abs(q - tr["q"][rows]).max()
        msg += f"; vs recorded q (same network): max |dq| {d:.2e}, argmax agreement {(q.argmax(1) == tr['q'][rows].argmax(1)).mean():.4f}"
        msg += f"; hidden vs recorded max |dh| {np.abs(np.maximum(pre, 0) - tr['hidden'][rows].astype(np.float32)).max():.3f}"
    msg += f"; max pre of unit 14 {pre[:, 14].max():.2f}, unit 16 {pre[:, 16].max():.2f}"
    print(msg, flush=True)
    np.savez_compressed(HERE / f"cache4_{call:03d}.npz", rows=rows, pre=pre, q=q)
