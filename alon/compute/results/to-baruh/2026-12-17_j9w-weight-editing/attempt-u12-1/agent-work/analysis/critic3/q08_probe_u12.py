"""Robustness probe of U12 (unit 12 = relu(pre227 - 16), Left -3.0) under realistic unseen-game variation.
Perturbations of all 4 frames (as in critic/c05_probe.py, critic2/k14_probe.py): 3 HUD swaps (picture rows 0-11 from
other recorded observations) and scene shifts of -1, -2/3, -1/3, +1/3, +2/3, +1 column (rows >= 12). (There is no
'?' block on screen at pipes 2-4, so the flash phase does not apply to U12's zones.)
A. PROTECTED-EARLY: every unique non-random observation before pipe 3 (x < 736) of calls 0-5 whose greedy action
   without U12 is Left (start, G1 air, pipe-2 apex brakes, gap 2-3). Report pre227 max / q99 and the number of variants
   whose Left decision (without U12) is removed by U12. Subset P2APEX = x 560-736 airborne.
B. PROTECTED-LATE: the same for x >= 990 (pit-1 run-up and edge, block group, pit 2, pairs, Koopa).
C. TARGETS: the 34 call-5 rows decided by U12: share of variants that keep "no Left" with U12, and without it.
Usage: python work/analysis/critic3/q08_probe_u12.py"""
import numpy as np
import torch
import torch.nn.functional as F

from q00_lib import load, nets, obs_for, features, HL, shift_cols, ZNAMES

torch.set_num_threads(4)
w = nets(["try4"])["try4"]
W7, b7 = torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"])
W9, b9 = torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"])
col12 = w["9.weight"][:, 12].astype(np.float64)


def run(obs):
    pres, qs = [], []
    for s in range(0, len(obs), 1000):
        f = torch.from_numpy(features(w, obs[s:s + 1000]))
        with torch.no_grad():
            pre = F.linear(f, W7, b7)
            q = F.linear(F.relu(pre), W9, b9)
        pres.append(pre.numpy().astype(np.float64))
        qs.append(q.numpy().astype(np.float64))
    return np.concatenate(pres), np.concatenate(qs)


rng = np.random.default_rng(12)
D = {c: load(c) for c in range(6)}
donor = np.concatenate([obs_for(D[c]["tr"], D[c]["rows"][rng.choice(len(D[c]["rows"]), 20, replace=False)])
                        for c in range(6)])


def variants(obs):
    v = {"original": obs}
    for k in range(3):
        o = obs.copy()
        o[:, :, :12, :] = donor[rng.choice(len(donor), len(obs))][:, :, :12, :]
        v[f"hud{k}"] = o
    for s in (-1, -2 / 3, -1 / 3, 1 / 3, 2 / 3, 1):
        v[f"scene{s:+.2f}"] = shift_cols(obs, s, keep_rows=12)
    return v


def protected(sel_fn, name):
    obs_l, air, seen = [], [], set()
    for c in range(6):
        d = D[c]
        q4 = d["Q_try4"].astype(np.float64)
        h12 = np.maximum(d["pre4"][:, 12].astype(np.float64), 0)
        g0 = (q4 - h12[:, None] * col12[None, :]).argmax(1)
        sel = np.flatnonzero(~d["random"] & sel_fn(d) & HL[g0])
        o = obs_for(d["tr"], d["rows"][sel])
        for k, i in zip(range(len(o)), sel):
            b = o[k].tobytes()
            if b not in seen:
                seen.add(b)
                obs_l.append(o[k])
                air.append(bool(d["airborne"][i]) and 560 <= d["x_before"][i] < 736)
    obs = np.stack(obs_l)
    air = np.array(air)
    print(f"\n=== {name}: {len(obs)} unique greedy-Left (without U12) observations; P2APEX subset {air.sum()}")
    tot_rem, tot_gl = 0, 0
    for vn, o in variants(obs).items():
        pre, q = run(o)
        p = pre[:, 227]
        h = np.maximum(pre[:, 12], 0)
        q0 = q - h[:, None] * col12[None, :]
        gl = HL[q0.argmax(1)]
        removed = gl & ~HL[q.argmax(1)]
        if vn != "original":
            tot_rem += removed.sum()
            tot_gl += gl.sum()
        pa = f"{p[air].max():6.2f}" if air.any() else "   -  "
        print(f"  {vn:12s} pre227 max {p.max():6.2f} q99 {np.quantile(p, .99):6.2f} (P2APEX max {pa}); "
              f"Left-greedy variants {gl.sum():4d}; pre227 > 16 on {(p > 16).sum():3d}; Left removed by U12 "
              f"{removed.sum():3d} (P2APEX {(removed & air).sum()})")
    print(f"  total over the 9 perturbations: Left removed {tot_rem} of {tot_gl} Left-greedy variants")


protected(lambda d: d["x_before"] < 736, "A. PROTECTED-EARLY (x < 736)")
protected(lambda d: d["x_before"] >= 990, "B. PROTECTED-LATE (x >= 990)")

# C. targets
d = D[5]
q4 = d["Q_try4"].astype(np.float64)
h12 = np.maximum(d["pre4"][:, 12].astype(np.float64), 0)
g4 = q4.argmax(1)
g0 = (q4 - h12[:, None] * col12[None, :]).argmax(1)
rows = np.flatnonzero((g0 != g4) & ~d["random"])
obs = obs_for(d["tr"], d["rows"][rows])
zone = np.array([ZNAMES[z] for z in d["zone"][rows]])
print(f"\n=== C. TARGETS: {len(rows)} call-5 rows decided by U12 (zones {dict(zip(*np.unique(zone, return_counts=True)))})")
res = {}
for vn, o in variants(obs).items():
    pre, q = run(o)
    h = np.maximum(pre[:, 12], 0)
    res[vn] = (~HL[q.argmax(1)], ~HL[(q - h[:, None] * col12[None, :]).argmax(1)], pre[:, 227])
assert res["original"][0].all() and not res["original"][1].any(), "exactness check failed"
for kind in ("hud", "scene"):
    names = [n for n in res if n.startswith(kind)]
    for zn in ("GAP34", "P4"):
        m = zone == zn
        ok = np.concatenate([res[n][0][m] for n in names])
        ok0 = np.concatenate([res[n][1][m] for n in names])
        print(f"  {kind:5s} {zn:6s} rows {m.sum():2d}: no-Left kept with U12 {ok.mean() * 100:5.1f}%, without U12 "
              f"{ok0.mean() * 100:5.1f}%")
print("\n  per-row (pre227 original; min over variants; variants keeping no-Left with U12):")
for j, i in enumerate(rows):
    kept = sum(int(res[n][0][j]) for n in res if n != "original")
    pmin = min(res[n][2][j] for n in res)
    print(f"   e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:4d} {zone[j]:6s} pre227 {res['original'][2][j]:6.2f} "
          f"min {pmin:6.2f}  kept {kept}/9")
