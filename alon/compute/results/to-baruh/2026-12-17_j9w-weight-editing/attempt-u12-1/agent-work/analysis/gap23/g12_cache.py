"""Exact try2 (work/try2.npz = step 2) pre-activations of Linear 7 (all 512 units) and Q on every recorded observation
of calls 0-3 whose 4 pictures are all recorded. Writes work/analysis/gap23/cache_CALL.npz: rows, pre (float32, n x 512),
q (float32, n x 12). Checks: call 2 q against the recorded q (same network), call 3 q against recorded q + 5 on Left
(try3a = try2 with Left biases -5), and q from pre against mario_tool.forward on a sample.
Usage: python work/analysis/gap23/g12_cache.py"""
import numpy as np
from g23lib import load, HERE, W_TRY2, valid_rows, obs_for, features, qh, HOLDS_L

w = W_TRY2()
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
for call in (0, 1, 2, 3):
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
    print(f"call {call}: {len(rows)} valid rows; max |q(pre) - forward| on 300 rows {np.abs(qf - q[:300]).max():.2e}")
    if call == 2:
        d = np.abs(q - tr["q"][rows]).max()
        print(f"   vs recorded q (same network): max |dq| {d:.2e}, argmax agreement {(q.argmax(1) == tr['q'][rows].argmax(1)).mean():.4f}")
    if call == 3:
        qr = tr["q"][rows].astype(np.float64).copy()
        qr[:, HOLDS_L] += 5.0
        print(f"   vs recorded q + 5 on Left: max |dq| {np.abs(q - qr).max():.2e}, argmax agreement {(q.argmax(1) == qr.argmax(1)).mean():.4f}")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", rows=rows, pre=pre, q=q)
