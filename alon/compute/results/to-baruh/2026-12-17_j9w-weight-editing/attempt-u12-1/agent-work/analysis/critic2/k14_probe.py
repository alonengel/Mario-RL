"""Robustness probe of the step-3 decisions in call 4 (unseen-game variation), offline.
Rows: every non-random call-4 row where E122 or E4 decides the try3 greedy action (removing the edit alone changes it).
Perturbations of all 4 frames (realistic ones, as in work/analysis/critic/c05_probe.py):
  HUD swap: picture rows 0-11 (score, coins, time) from another recorded call-4 observation (3 donors per row);
  scene shift by s columns (rows >= 12; 1/3 column = 1 screen px), s = -1, -2/3, -1/3, +1/3, +2/3, +1.
For each zone/edit group: share of perturbed variants whose try3 greedy action keeps the intended class
(E122: holds A; E4: not Left), and the same share for try3 without the edit (how much the edit itself carries it).
Usage: python work/analysis/critic2/k14_probe.py"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from k00_lib import load, nets, obs_for, features, HA, HL, ZNAMES, ROOT

sys.path.insert(0, str(ROOT / "work" / "analysis" / "critic"))
from crlib import shift_cols  # noqa: E402

torch.set_num_threads(4)
w = nets(["try3"])["try3"]
W7, b7 = torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"])
W9, b9 = torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"])
W9n = w["9.weight"].astype(np.float64)


def run(obs):
    f = torch.from_numpy(features(w, obs))
    with torch.no_grad():
        pre = F.linear(f, W7, b7)
        q = F.linear(F.relu(pre), W9, b9)
    return pre.numpy().astype(np.float64), q.numpy().astype(np.float64)


def without(pre, q, edit):
    h = np.maximum(pre, 0)
    q0 = q.copy()
    if edit == "E122":
        q0[:, 5] -= 0.6 * h[:, 122]
    else:
        q0 -= h[:, [4]] * W9n[:, 4][None, :]
    return q0


d = load(4)
pre_r = d["pre3"].astype(np.float64)
q_r = d["Q_try3"].astype(np.float64)
g = q_r.argmax(1)
rows, groups = [], []
for edit in ("E122", "E4"):
    dec = (without(pre_r, q_r, edit).argmax(1) != g) & ~d["random"]
    for i in np.flatnonzero(dec):
        z = ZNAMES[d["zone"][i]]
        z = {"P4": "P4/PIT1RUN", "PIT1RUN": "P4/PIT1RUN"}.get(z, z)
        rows.append(i)
        groups.append((edit, z))
rows = np.array(rows)
obs = obs_for(d["tr"], d["rows"][rows])
rng = np.random.default_rng(4)
donor_rows = d["rows"][rng.choice(len(d["rows"]), 60, replace=False)]
donors = obs_for(d["tr"], donor_rows)
variants = {}
for k in range(3):
    o = obs.copy()
    o[:, :, :12, :] = donors[rng.choice(len(donors), len(obs))][:, :, :12, :]
    variants[f"hud{k}"] = o
for s in (-1, -2 / 3, -1 / 3, 1 / 3, 2 / 3, 1):
    variants[f"scene{s:+.2f}"] = shift_cols(obs, s, keep_rows=12)
res = {}
for name, o in variants.items():
    pre, q = run(o)
    res[name] = (q.argmax(1), without(pre, q, "E122").argmax(1), without(pre, q, "E4").argmax(1))
pre0, q0 = run(obs)
assert np.array_equal(q0.argmax(1), g[rows]), "exactness check failed"
print(f"{len(rows)} decided rows; exact try3 greedy reproduced on all of them")
keys = sorted(set(groups))
for kind in ("hud", "scene"):
    names = [n for n in variants if n.startswith(kind)]
    print(f"\n--- {kind} perturbations ({', '.join(names)})")
    for key in keys:
        idx = [j for j, gg in enumerate(groups) if gg == key]
        ok, ok0 = [], []
        for n in names:
            g3, g_no122, g_no4 = res[n]
            gm = g_no122 if key[0] == "E122" else g_no4
            for j in idx:
                if key[0] == "E122":
                    ok.append(HA[g3[j]])
                    ok0.append(HA[gm[j]])
                else:
                    ok.append(not HL[g3[j]])
                    ok0.append(not HL[gm[j]])
        print(f"   {key[0]:4s} {key[1]:10s} rows {len(idx):3d}: intended class kept with the edit {np.mean(ok) * 100:5.1f}%, "
              f"without it {np.mean(ok0) * 100:5.1f}%")
# the pair take-offs in detail
print("\npair take-off rows (E122, on the ground, A released before):")
for j, i in enumerate(rows):
    if groups[j][0] == "E122" and d["zone"][i] == ZNAMES.index("PAIR") and d["on_ground"][i] and d["a_held_prev"][i] == 0:
        kept = {n: bool(HA[res[n][0][j]]) for n in variants}
        print(f"   e{d['episode'][i]} s{d['step'][i]} x{d['x_before'][i]}: jump kept in {sum(kept.values())}/{len(kept)} "
              f"variants; lost in {[n for n, v in kept.items() if not v]}")
