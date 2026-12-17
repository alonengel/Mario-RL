"""Safety probe for a lower unit-4 threshold: on every non-random greedy-Left row before pipe 3 (x < 736) of calls 0-4
(the only rows where a Left veto could change a decision there; includes the pipe-2 apex brakes), apply realistic
perturbations (3 HUD swaps; scene shifts of -1, -2/3, -1/3, +1/3, +2/3, +1 column) and report:
pre230 max / q99, and how many variants would have their Left decision removed by unit 4 = relu(pre230 - T) with
Left -2.0 per unit, for T = 31 (step 3) and T = 28.
Usage: python work/analysis/critic2/k27_probe_pre230.py"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from k00_lib import load, nets, obs_for, features, HL, ROOT

sys.path.insert(0, str(ROOT / "work" / "analysis" / "critic"))
from crlib import shift_cols  # noqa: E402

torch.set_num_threads(4)
w = nets(["try3"])["try3"]
W7, b7 = torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"])
W9, b9 = torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"])
col4 = w["9.weight"][:, 4].astype(np.float64)


def run(obs):
    f = torch.from_numpy(features(w, obs))
    with torch.no_grad():
        pre = F.linear(f, W7, b7)
        q = F.linear(F.relu(pre), W9, b9)
    return pre.numpy().astype(np.float64), q.numpy().astype(np.float64)


obs_l, seen = [], set()
donor = []
rng = np.random.default_rng(28)
for call in range(5):
    d = load(call)
    q = d["Q_try3"].astype(np.float64)
    g = q.argmax(1)
    sel = np.flatnonzero(~d["random"] & (d["x_before"] < 736) & HL[g])
    o = obs_for(d["tr"], d["rows"][sel])
    for k in range(len(o)):
        b = o[k].tobytes()
        if b not in seen:
            seen.add(b)
            obs_l.append(o[k])
    donor.append(obs_for(d["tr"], d["rows"][rng.choice(len(d["rows"]), 20, replace=False)]))
obs = np.stack(obs_l)
donor = np.concatenate(donor)
print(f"unique greedy-Left observations before pipe 3 (calls 0-4): {len(obs)}")
variants = {"original": obs}
for k in range(3):
    o = obs.copy()
    o[:, :, :12, :] = donor[rng.choice(len(donor), len(obs))][:, :, :12, :]
    variants[f"hud{k}"] = o
for s in (-1, -2 / 3, -1 / 3, 1 / 3, 2 / 3, 1):
    variants[f"scene{s:+.2f}"] = shift_cols(obs, s, keep_rows=12)
for name, o in variants.items():
    pre, q = run(o)
    p = pre[:, 230]
    h_now = np.maximum(p - 31.0, 0)
    q_base = q - h_now[:, None] * col4[None, :]        # without unit 4
    gl = HL[q_base.argmax(1)]                           # Left greedy without the veto
    out = [f"{name:12s} pre230 max {p.max():6.2f} q99 {np.quantile(p, .99):6.2f}; Left-greedy variants {gl.sum()}"]
    for T in (31.0, 28.0):
        qT = q_base + np.maximum(p - T, 0)[:, None] * col4[None, :]
        removed = gl & ~HL[qT.argmax(1)]
        out.append(f"T={T:.0f}: Left removed {removed.sum()} (pre230 > T on {(p > T).sum()})")
    print("; ".join(out))
