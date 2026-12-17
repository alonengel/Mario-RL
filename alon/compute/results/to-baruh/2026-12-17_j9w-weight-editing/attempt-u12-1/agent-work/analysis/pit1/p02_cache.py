"""Exact step-3 (work/try3.npz) forward pass on every valid recorded row of calls 0-4.

Writes work/analysis/pit1/cache3_CCC.npz with
  rows  : trace row index of each valid row (all 4 pictures recorded)
  q     : (n, 12) step-3 Q
  pre   : (n, 512) step-3 pre-activations of Linear 7 (before ReLU)
  zrows : the subset of rows with x_before in [850, 1250] (pipe-4 / pit-1 zone)
  feat  : (len(zrows), 3136) conv features of those rows (float32)
Check: for call 4 (played by try3) the recorded q must match (max |dQ| and argmax agreement are printed).
Usage: python p02_cache.py
"""
import numpy as np
import torch

from p1lib import HERE, TRY3, CALLS, load_call, valid_rows, obs_for, load_weights

w = load_weights(TRY3)
tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}
import torch.nn.functional as F


def feats(obs):
    x = torch.from_numpy(np.ascontiguousarray(obs)).float().div_(255.0)
    x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
    x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
    return F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)


for call in CALLS:
    res, tr = load_call(call)
    rows = valid_rows(tr)
    qs, pres, zf, zr = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(rows), 512):
            r = rows[s:s + 512]
            f = feats(obs_for(tr, r))
            pre = F.linear(f, tw["7.weight"], tw["7.bias"])
            h = F.relu(pre)
            q = F.linear(h, tw["9.weight"], tw["9.bias"])
            qs.append(q.numpy())
            pres.append(pre.numpy())
            xb = tr["x_before"][r]
            sel = (xb >= 850) & (xb <= 1250)
            if sel.any():
                zf.append(f.numpy()[sel])
                zr.append(r[sel])
    q = np.concatenate(qs)
    pre = np.concatenate(pres)
    zrows = np.concatenate(zr) if zr else np.zeros(0, np.int64)
    feat = np.concatenate(zf) if zf else np.zeros((0, 3136), np.float32)
    np.savez(HERE / f"cache3_{call:03d}.npz", rows=rows, q=q, pre=pre, zrows=zrows, feat=feat)
    msg = f"call {call}: {len(rows)} valid rows of {len(tr['episode'])}; zone rows {len(zrows)}"
    if call == 4:
        dq = np.abs(q - tr["q"][rows]).max()
        agree = (q.argmax(1) == tr["q"][rows].argmax(1)).mean()
        msg += f" | check vs recorded: max |dQ| {dq:.2e}, argmax agreement {agree * 100:.2f} %"
    print(msg, flush=True)
