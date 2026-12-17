"""Exact step-4 cache for calls 0-5 (all valid rows = rows whose 4 pictures are recorded).
Stores: rows, pre (n, 512) float32 = Linear-7 pre-activations of try4 (live units are identical in every network so far),
q4 (n, 12) float32 = Q of try4 (float64 path from the conv features), and the conv features of the far rows
(x_before >= 1380) as float32.
Exactness checks: q4 against util.qh (= mario_tool.forward) on a sample; for call 5 (played by try4) against the recorded q.
Usage: python work/analysis/koopa/ko01_cache.py
"""
import numpy as np
from kolib import load, valid_rows, obs_for, features, qh, step4, HERE

w4 = step4()
W7, b7, W9, b9 = (w4[k].astype(np.float64) for k in ("7.weight", "7.bias", "9.weight", "9.bias"))
for call in range(6):
    res, tr, z = load(call)
    rows = valid_rows(tr)
    far = rows[tr["x_before"][rows] >= 1380]
    pre_all, q_all, far_feat = [], [], []
    for s in range(0, len(rows), 1024):
        r = rows[s:s + 1024]
        f = features(w4, obs_for(tr, r)).astype(np.float64)
        pre = f @ W7.T + b7
        q = np.maximum(pre, 0) @ W9.T + b9
        pre_all.append(pre.astype(np.float32))
        q_all.append(q.astype(np.float32))
        sel = np.isin(r, far)
        if sel.any():
            far_feat.append(f[sel].astype(np.float32))
    pre = np.concatenate(pre_all)
    q4 = np.concatenate(q_all)
    far_feat = np.concatenate(far_feat) if far_feat else np.zeros((0, 3136), np.float32)
    samp = np.unique(np.concatenate([rows[:: max(1, len(rows) // 300)], far[::3]]))
    qx, hx = qh(w4, obs_for(tr, samp))
    idx = np.searchsorted(rows, samp)
    msg = (f"call {call}: {len(rows)} valid rows of {len(tr['episode'])}, {len(far)} far rows; |q4 - qh| max "
           f"{np.abs(qx - q4[idx]).max():.2e}, argmax agree {(qx.argmax(1) == q4[idx].argmax(1)).mean():.4f}")
    if call == 5:
        rq = tr["q"][rows]
        msg += (f"; vs recorded (call 5 = try4): max |dq| {np.abs(rq - q4).max():.2e}, "
                f"argmax agree {(rq.argmax(1) == q4.argmax(1)).mean():.5f}; "
                f"|hidden - recorded| max {np.abs(np.maximum(pre, 0) - tr['hidden'][rows].astype(np.float32)).max():.3f}")
    dead = {u: float(pre[:, u].max()) for u in (11, 13)}
    msg += f"; reserved units max pre {dead}"
    print(msg, flush=True)
    np.savez_compressed(HERE / f"cache4_{call:03d}.npz", rows=rows, pre=pre, q4=q4, far_rows=far, far_feat=far_feat)
