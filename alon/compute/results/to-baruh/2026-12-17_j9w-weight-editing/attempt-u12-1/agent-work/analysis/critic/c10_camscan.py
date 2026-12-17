"""Camera-offset scan: every non-stuck valid row of calls 0-3 is re-evaluated with the scene (rows >= 12, HUD fixed)
shifted by k whole picture columns, k = -3..+3 (camera +-3k screen px with Mario at the same level x; whole-column
shifts need no interpolation). Saves pre-activations of all 512 units of try2 (float32) per k to camscan_k.npz,
so candidate edits built from 7.*-row copies and 9.* changes can be evaluated on the shifted states without
recomputing the convolutions.
Usage: python work/analysis/critic/c10_camscan.py"""
import numpy as np
import torch
import torch.nn.functional as F

from crlib import HERE, load, nets, obs_for, features, shift_cols

torch.set_num_threads(4)
w = nets()["try2"]
W7, b7 = torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"])
meta = {k: [] for k in ("call", "idx")}
obs_list = []
for c in (0, 1, 2, 3):
    d = load(c)
    keep = ~d["stuck_q"].astype(bool) if c == 0 else np.ones(len(d["rows"]), bool)
    idx = np.flatnonzero(keep)
    meta["call"].append(np.full(len(idx), c))
    meta["idx"].append(idx)
    obs_list.append(obs_for(d["tr"], d["rows"][idx]))
obs = np.concatenate(obs_list)
call = np.concatenate(meta["call"])
idx = np.concatenate(meta["idx"])
print(f"rows {len(obs)}")
for k in (-3, -2, -1, 0, 1, 2, 3):
    pres = []
    for s in range(0, len(obs), 2000):
        o = obs[s:s + 2000]
        if k:
            o = shift_cols(o, k, keep_rows=12)
        f = torch.from_numpy(features(w, o))
        with torch.no_grad():
            pres.append(F.linear(f, W7, b7).numpy().astype(np.float32))
    pre = np.concatenate(pres)
    np.savez_compressed(HERE / f"camscan_{k:+d}.npz", pre=pre, call=call, idx=idx)
    print(f"k {k:+d} done", flush=True)
