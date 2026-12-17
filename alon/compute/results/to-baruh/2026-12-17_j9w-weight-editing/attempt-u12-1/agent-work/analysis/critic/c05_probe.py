"""Robustness probes for the copy units (try2) on recorded observations of calls 0-3.

Probe rows (deduplicated by observation bytes): for each copy unit, every non-random row where it decides the try2 greedy
action, every non-random row with a 'gain headroom' < 4 (c03 definition), and every row with pre_src > T - 3.
Perturbations of all 4 frames:
  scene shift s columns (rows >= 12 only; the HUD stays): models a different camera alignment (1/3 column = 1 screen px)
  whole-picture shift (HUD moves too), vertical scene shift (not physical in 1-1, sensitivity only)
  HUD swap: rows 0-11 (score, coins, time) taken from another recorded observation (3 donors)
  brightness +-3 grey levels, swap of the two oldest frames, oldest frame replaced by the second oldest (not physical)
For every probe: d(pre_src), whether the unit fires (pre > T), whether the unit decides the greedy action, and whether
try2's greedy action changed. Output: out_c05_probe.txt and probe_results.npz.
Usage: python work/analysis/critic/c05_probe.py"""
import numpy as np
import torch
import torch.nn.functional as F

from crlib import (HERE, load, nets, obs_for, features, COPIES, COPY_NAME, ZNAMES, SH, HA, HL, shift_cols, shift_rows)

torch.set_num_threads(4)
W = nets()
w = W["try2"]
W7 = torch.from_numpy(w["7.weight"])
b7 = torch.from_numpy(w["7.bias"])
W9 = torch.from_numpy(w["9.weight"])
b9 = torch.from_numpy(w["9.bias"])
W9n = w["9.weight"].astype(np.float64)
TARGET = {0: [(640, 735), (770, 912), (944, 1104)], 7: [(700, 770), (860, 950)], 1: [(1255, 1376)],
          2: [(1330, 1430), (1040, 1110)], 10: [(235, 275)]}


def run(obs):
    f = torch.from_numpy(features(w, obs))
    with torch.no_grad():
        pre = F.linear(f, W7, b7)
        q = F.linear(F.relu(pre), W9, b9)
    return pre.numpy().astype(np.float64), q.numpy().astype(np.float64)


def decides(pre, q, u):
    h = np.maximum(pre[:, u], 0)
    q0 = q - h[:, None] * W9n[:, u][None, :]
    return q0.argmax(1) != q.argmax(1), q0


# ---- collect probe rows
D = [load(c) for c in (0, 1, 2, 3)]
sel = []  # (call, local index)
for d in D:
    pre = d["pre2"].astype(np.float64)
    q = d["Q_try2"].astype(np.float64)
    keep = np.zeros(len(pre), bool)
    for u, (src, T, push) in COPIES.items():
        dec, q0 = decides(pre, q, u)
        g0 = q0.argmax(1)
        if u == 2:
            need = np.where(HL[g0], q0[:, HL].max(1) - q0[:, ~HL].max(1), np.inf)
        else:
            (a, pw), = push.items()
            oth = q0.copy()
            oth[:, a] = -np.inf
            need = np.where(g0 == a, np.inf, (oth.max(1) - q0[:, a]) / pw)
        gain = T + need - pre[:, src]
        keep |= (dec & ~d["random"]) | ((gain < 4) & ~d["random"]) | (pre[:, src] > T - 3)
    for i in np.flatnonzero(keep):
        sel.append((d["call"], i))
print(f"candidate rows {len(sel)}")
obs_all, meta, seen = [], [], {}
for call, i in sel:
    d = D[call]
    o = obs_for(d["tr"], d["rows"][i:i + 1])[0]
    key = o.tobytes()
    if key in seen:
        continue
    seen[key] = len(obs_all)
    obs_all.append(o)
    meta.append((call, i))
obs_all = np.stack(obs_all)
n = len(obs_all)
print(f"unique observations {n}")
cols = {k: np.array([D[c][k][i] for c, i in meta]) for k in ("episode", "step", "x_before", "zone", "random",
                                                                   "on_ground", "ascending", "descending")}
cols["call"] = np.array([c for c, _ in meta])

# HUD donors: random recorded observations from other games
rng = np.random.default_rng(12345)
donor_pool = np.concatenate([obs_for(D[c]["tr"], D[c]["rows"][rng.choice(len(D[c]["rows"]), 40, replace=False)])
                             for c in (0, 1, 2, 3)])

PROBES = {}
for s in (-4, -2, -1, -2 / 3, -1 / 3, 1 / 3, 2 / 3, 1, 2, 4):
    PROBES[f"scene{s:+.2f}"] = ("scene", s)
for s in (-1, 1):
    PROBES[f"whole{s:+d}"] = ("whole", s)
for s in (-1 / 3, 1 / 3):
    PROBES[f"vert{s:+.2f}"] = ("vert", s)
for k in range(3):
    PROBES[f"hud{k}"] = ("hud", k)
PROBES["bright+3"] = ("bright", 3)
PROBES["bright-3"] = ("bright", -3)
PROBES["swap01"] = ("swap", 0)
PROBES["dup1"] = ("dup", 0)


def perturb(obs, kind, s):
    if kind == "scene":
        return shift_cols(obs, s, keep_rows=12)
    if kind == "whole":
        return shift_cols(obs, s)
    if kind == "vert":
        return shift_rows(obs, s, keep_rows=12)
    if kind == "hud":
        out = obs.copy()
        donors = donor_pool[rng.choice(len(donor_pool), len(obs))]
        out[:, :, :12, :] = donors[:, :, :12, :]
        return out
    if kind == "bright":
        return np.clip(obs.astype(np.int16) + s, 0, 255).astype(np.uint8)
    if kind == "swap":
        return obs[:, [1, 0, 2, 3]]
    if kind == "dup":
        return obs[:, [1, 1, 2, 3]]
    raise ValueError(kind)


pre0, q0 = run(obs_all)
g_base = q0.argmax(1)
res = {"pre0": pre0[:, [0, 1, 2, 7, 10, 153, 367, 189, 37, 139]], "q0": q0, "meta_call": cols["call"]}
for k, v in cols.items():
    res[f"m_{k}"] = v
dec0 = {u: decides(pre0, q0, u)[0] for u in COPIES}
tmask = {}
for u in COPIES:
    m = np.zeros(n, bool)
    for lo, hi in TARGET[u]:
        m |= (cols["x_before"] >= lo) & (cols["x_before"] < hi)
    tmask[u] = m
lines = []
for pname, (kind, s) in PROBES.items():
    pre, q = run(perturb(obs_all, kind, s))
    g = q.argmax(1)
    res[f"pre_{pname}"] = pre[:, [0, 1, 2, 7, 10, 153, 367, 189, 37, 139]]
    res[f"q_{pname}"] = q
    parts = [f"{pname:12s} greedy changed {np.mean(g != g_base) * 100:5.1f}%"]
    for u, (src, T, push) in COPIES.items():
        dp = pre[:, src] - pre0[:, src]
        dec, _ = decides(pre, q, u)
        fire0, fire = pre0[:, src] > T, pre[:, src] > T
        lost = dec0[u] & ~dec & tmask[u]
        new_out = ~dec0[u] & dec & ~tmask[u]
        parts.append(f"u{u}: sd(dpre) {dp.std():5.2f} |dpre|q90 {np.quantile(np.abs(dp), .9):5.2f} "
                     f"fire {fire0.sum()}->{fire.sum()} (on {(~fire0 & fire).sum()}, off {(fire0 & ~fire).sum()}) "
                     f"target-decided lost {lost.sum()}/{(dec0[u] & tmask[u]).sum()} new outside {new_out.sum()}")
    lines.append("\n   ".join(parts))
    print(lines[-1], flush=True)
np.savez_compressed(HERE / "probe_results.npz", **res)
with open(HERE / "out_c05_probe.txt", "w", encoding="utf-8") as fh:
    fh.write(f"unique probe observations {n}\n" + "\n".join(lines) + "\n")
