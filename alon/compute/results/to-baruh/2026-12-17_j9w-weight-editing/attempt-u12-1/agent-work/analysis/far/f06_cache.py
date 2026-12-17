"""Exact step-3 cache for calls 0-4 (all valid rows): Linear-7 pre-activations of all 512 units (try3 rows; live
units are identical in every network), Q of try3, and the conv features of the far rows (x_before >= 1380, float16).
Exactness check: Q from the features path against util.qh (= mario_tool.forward) on a sample, and against the
recorded Q of call 4 (played by try3).
Output: work/analysis/far/cache3_CALL.npz with rows, pre (n, 512) float32, q3 (n, 12), far_rows, far_feat.
Usage: python work/analysis/far/f06_cache.py
"""
import numpy as np
from farlib import load, valid_rows, obs_for, features, qh, step, HERE

w3 = step(3)
W7, b7, W9, b9 = (w3[k].astype(np.float64) for k in ("7.weight", "7.bias", "9.weight", "9.bias"))
for call in range(5):
    res, tr, z = load(call)
    rows = valid_rows(tr)
    pre_all, q_all = [], []
    far = rows[tr["x_before"][rows] >= 1380]
    far_feat = []
    for s in range(0, len(rows), 2048):
        r = rows[s:s + 2048]
        obs = obs_for(tr, r)
        f = features(w3, obs).astype(np.float64)
        pre = f @ W7.T + b7
        q = np.maximum(pre, 0) @ W9.T + b9
        pre_all.append(pre.astype(np.float32))
        q_all.append(q.astype(np.float32))
        sel = np.isin(r, far)
        if sel.any():
            far_feat.append(f[sel].astype(np.float16))
    pre = np.concatenate(pre_all)
    q3 = np.concatenate(q_all)
    far_feat = np.concatenate(far_feat) if far_feat else np.zeros((0, 3136), np.float16)
    # exactness: util.qh on a sample of 256 rows (+ all far rows if few)
    samp = np.unique(np.concatenate([rows[:: max(1, len(rows) // 256)], far[:256]]))
    qx, hx = qh(w3, obs_for(tr, samp))
    idx = np.searchsorted(rows, samp)
    err = np.abs(qx - q3[idx]).max()
    agree = (qx.argmax(1) == q3[idx].argmax(1)).mean()
    msg = f"call {call}: {len(rows)} valid rows, {len(far)} far rows; |q - qh| max {err:.2e}, argmax agree {agree:.3f}"
    if call == 4:
        rq = tr["q"][rows]
        msg += (f"; vs recorded (call 4 = try3): max |dq| {np.abs(rq - q3).max():.2e}, "
                f"argmax agree {(rq.argmax(1) == q3.argmax(1)).mean():.4f}")
    print(msg)
    np.savez_compressed(HERE / f"cache3_{call:03d}.npz", rows=rows, pre=pre, q3=q3, far_rows=far, far_feat=far_feat)
