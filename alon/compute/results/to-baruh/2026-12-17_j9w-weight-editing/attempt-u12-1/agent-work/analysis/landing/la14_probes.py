"""Robustness probes for restricted copies (critic/REPORT.md section 3 conventions), on the ground-level LAND rows and on a
sample of forbidden rows (K1, K2, POST1, RUN) of calls 0-4:
  HUD swap: picture rows 0-11 (score, coins, time) of all 4 frames replaced by those of a random other recorded observation
  scene shift +-1 column (rows >= 12 only; = a camera offset of ~3 screen px), and +-1/3 column
For each copy: sd and q90 of |delta pre|, and how the LAND-vs-forbidden separation changes (share of LAND rows above the
forbidden q99 of the unperturbed rows).
Usage: python work/analysis/landing/la14_probes.py U:R0-R1:C0-C1 [...]"""
import sys

import numpy as np

from lalib import HERE, CALLS, load, obs_for, features, load_weights, NETS, shift_cols

specs = sys.argv[1:] or ["139:5-6:1-4"]
S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
w = load_weights(NETS["try3"])
rng = np.random.default_rng(11)
gl = S["level"] == 0
nonstuck = ~S["stuck"].astype(bool)
LAND = (S["set"] == sid["LAND"]) & gl & nonstuck
FORB = np.isin(S["set"], [sid[k] for k in ("K1", "K2", "POST1", "RUN")]) & gl & nonstuck
pick_l = np.flatnonzero(LAND)
pick_f = np.sort(rng.choice(np.flatnonzero(FORB), 1500, replace=False))
pick = np.concatenate([pick_l, pick_f])
islan = np.concatenate([np.ones(len(pick_l), bool), np.zeros(len(pick_f), bool)])
offs = np.cumsum([0] + [len(np.load(HERE / f"cache_{c:03d}.npz")["rows"]) for c in CALLS])
obs = np.zeros((len(pick), 4, 84, 84), np.uint8)
donors = []
for ci, c in enumerate(CALLS):
    d = load(c, with_state=False)
    m = (pick >= offs[ci]) & (pick < offs[ci + 1])
    obs[m] = obs_for(d["tr"], d["rows"][pick[m] - offs[ci]])
    donors.append(obs_for(d["tr"], d["rows"][rng.choice(len(d["rows"]), 40, replace=False)]))
donors = np.concatenate(donors)
rows = {}
for s in specs:
    p = s.split(":")
    u = int(p[0])
    mask = np.ones((7, 7), bool)
    if len(p) > 1:
        mask[:] = False
        r0, r1 = (int(v) for v in p[1].split("-"))
        c0, c1 = (int(v) for v in p[2].split("-"))
        mask[r0:r1 + 1, c0:c1 + 1] = True
    rows[s] = ((w["7.weight"][u].astype(np.float64).reshape(64, 7, 7) * mask[None]).reshape(-1), float(w["7.bias"][u]))


def pre_of(o):
    f = features(w, o).astype(np.float64)
    return {s: f @ r + b for s, (r, b) in rows.items()}


base = pre_of(obs)
probes = {}
hud = obs.copy()
hud[:, :, :12, :] = donors[rng.choice(len(donors), len(obs))][:, :, :12, :]
probes["HUD swap"] = hud
for sh in (-1, 1, -1 / 3, 1 / 3):
    probes[f"scene {sh:+.2f} col"] = shift_cols(obs, sh, keep_rows=12)
out = [f"LAND rows {len(pick_l)}, forbidden sample {len(pick_f)} (K1, K2, POST1, RUN; ground level)"]
for s in specs:
    b = base[s]
    thr = np.quantile(b[~islan], 0.99)
    out.append(f"\n== {s}: unperturbed: LAND median {np.median(b[islan]):.2f}, forbidden q99 {thr:.2f}, LAND above it "
               f"{(b[islan] > thr).mean():.3f}")
    for pn, po in probes.items():
        v = pre_of(po)[s]
        dv = v - b
        out.append(f"   {pn:16s} sd(delta) LAND {dv[islan].std():.2f} forbidden {dv[~islan].std():.2f}; |delta| q90 "
                   f"{np.quantile(np.abs(dv), .9):.2f}; LAND above the unperturbed forbidden q99: {(v[islan] > thr).mean():.3f}; "
                   f"forbidden above it: {(v[~islan] > thr).mean():.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "out_la14_probes.txt").write_text(txt, encoding="utf-8")
