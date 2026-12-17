"""Robustness probe of G1R (units 5/6: R+B push 5.75 * clip(pre122 - 18.5, 0, 2)) under realistic unseen-game variation.
Row sets (unique observations, non-random rows, calls 0-5; try4 decisions):
  TARGET   call-5 rows decided by G1R at the first Goomba (A-held landings; e7 s35 included)
  NEXT     the decision after each call-5 G1 target (the designed jump: must stay A)
  PAIRMIS  call-5 rows decided by G1R at the post-pit-2 pair (e1 s151, e5 s164)
  TO_G1    take-offs at x 236-310: can_jump and greedy without G1R holds A (must not be delayed)
  TO_PAIR  take-offs at x 1440-1540 (same definition)
  KHOLD    G1 rows (x 236-310) in the air where greedy without G1R holds A and G1R is active or pre122 > 12
Perturbations: 3 HUD swaps; '?'-block flash transplants (partners from other games with identical cameras in all 4
frames; static pixels that differ outside the HUD, Mario's boxes and the Goomba corner are copied; up to 6 partners;
as in critic/c31_flash_pairs.py); scene shifts of +-1/3 column (all sets) and +-2/3, +-1 column (pair sets only: the
camera is locked to Mario at the first Goomba).
For each set: share of variants with the intended outcome (TARGET/PAIRMIS: A released; NEXT/TO/KHOLD: A kept), with G1R
and without it, and the pre122 range.
Usage: python work/analysis/critic3/q09_probe_g1r.py"""
import numpy as np
import torch
import torch.nn.functional as F

from q00_lib import load, nets, obs_for, features, HA, shift_cols, edit_term, SH

torch.set_num_threads(4)
w = nets(["try4"])["try4"]
W7, b7 = torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"])
W9, b9 = torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"])
c5, c6 = w["9.weight"][:, 5].astype(np.float64), w["9.weight"][:, 6].astype(np.float64)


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


def without(pre, q):
    return q - np.maximum(pre[:, [5]], 0) * c5[None, :] - np.maximum(pre[:, [6]], 0) * c6[None, :]


rng = np.random.default_rng(5)
D = {c: load(c) for c in range(6)}
donor = np.concatenate([obs_for(D[c]["tr"], D[c]["rows"][rng.choice(len(D[c]["rows"]), 20, replace=False)])
                        for c in range(6)])
items, seen = [], set()


def add(c, k, kind):
    d = D[c]
    i = d["rows"][k]
    z = d["tr"]
    if i < 3 or z["episode"][i - 3] != z["episode"][i]:
        return
    o = obs_for(d["tr"], d["rows"][k:k + 1])[0]
    key = (kind, o.tobytes())
    if key in seen:
        return
    seen.add(key)
    # per-frame camera and Mario box from the state rows of the 4 frames (valid rows are consecutive in the episode)
    st = dict(np.load(d["state_path"])) if "state_path" in d else None
    items.append(dict(c=c, k=k, ep=int(d["episode"][k]), st=int(d["step"][k]), x=int(d["x_before"][k]), kind=kind, o=o,
                      cams=tuple(int(CAM[c][i - 3 + j]) for j in range(4)),
                      boxes=[(int(ROWB[c][i - 3 + j]), float(COLP[c][i - 3 + j])) for j in range(4)],
                      p=float(d["pre4"][k, 5] + 18.5)))


from q00_lib import ROOT  # noqa: E402
CAM, ROWB, COLP = {}, {}, {}
for c in range(6):
    zz = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{c:03d}.npz"))
    CAM[c], ROWB[c], COLP[c] = zz["camera_x"], zz["mario_row_bottom"], zz["mario_col_pred"]

for c in range(6):
    d = D[c]
    q4 = d["Q_try4"].astype(np.float64)
    g4 = q4.argmax(1)
    g0 = (q4 - edit_term(d, "G1R")).argmax(1)
    x = d["x_before"]
    nr = ~d["random"]
    dec = (g0 != g4) & nr
    for k in np.flatnonzero(nr):
        if c == 5 and dec[k] and x[k] < 400:
            add(c, k, "TARGET")
            nk = d["row_of"].get((int(d["episode"][k]), int(d["step"][k]) + 1))
            if nk is not None and HA[g4[nk]]:
                add(c, nk, "NEXT")
        elif c == 5 and dec[k] and 1440 <= x[k] < 1540:
            add(c, k, "PAIRMIS")
        elif d["can_jump"][k] == 1 and HA[g0[k]] and 236 <= x[k] <= 310:
            add(c, k, "TO_G1")
        elif d["can_jump"][k] == 1 and HA[g0[k]] and 1440 <= x[k] < 1540:
            add(c, k, "TO_PAIR")
        elif HA[g0[k]] and 236 <= x[k] <= 330 and d["pre4"][k, 5] + 18.5 > 12:
            # K1-K3: 1-3 decisions after a jump start, A held by the recorded actions since the jump start
            ep_, st_ = int(d["episode"][k]), int(d["step"][k])
            for back in (1, 2, 3):
                kk = d["row_of"].get((ep_, st_ - back))
                if kk is None:
                    break
                if not HA[d["action"][kk]]:
                    break
                if d["jump_start"][kk] == 1:
                    add(c, k, "KHOLD")
                    break
kinds = ["TARGET", "NEXT", "PAIRMIS", "TO_G1", "TO_PAIR", "KHOLD"]
print("rows: " + ", ".join(f"{kd} {sum(1 for it in items if it['kind'] == kd)}" for kd in kinds))
n_items = len(items)
# flash partner pool: every unique valid observation at x 236-320 (calls 0-5), any state
for c in range(6):
    d = D[c]
    for k in np.flatnonzero((d["x_before"] >= 236) & (d["x_before"] <= 320)):
        add(c, k, "POOL")
g1_pool = [it for it in items if it["x"] < 400]
pool_items = items[n_items:]
items = items[:n_items]
print(f"flash partner pool at the first Goomba: {len(pool_items)} unique observations")


def variants(a):
    out = {"orig": [a["o"]]}
    out["hud"] = []
    for _ in range(3):
        o2 = a["o"].copy()
        o2[:, :12, :] = donor[rng.integers(len(donor))][:, :12, :]
        out["hud"].append(o2)
    fl = []
    pool = g1_pool if a["x"] < 400 else [it for it in items if it["x"] >= 1400]
    for b in pool:
        if b is a or b["cams"] != a["cams"] or (b["c"], b["ep"]) == (a["c"], a["ep"]):
            continue
        m = np.abs(a["o"].astype(int) - b["o"].astype(int)) > 12
        m[:, :12, :] = False
        for j in range(4):
            for (bot, col) in (a["boxes"][j], b["boxes"][j]):
                c0, c1 = max(int(col) - 5, 0), min(int(col) + 6, 84)
                m[j, max(bot - 9, 0):min(bot + 3, 84), c0:c1] = False
        m[:, 60:, 60:] = False
        if not m.any():
            continue
        o2 = a["o"].copy()
        o2[m] = b["o"][m]
        fl.append(o2)
        if len(fl) >= 6:
            break
    out["flash"] = fl
    shifts = (-1 / 3, 1 / 3) if a["x"] < 400 else (-1, -2 / 3, -1 / 3, 1 / 3, 2 / 3, 1)
    out["shift"] = [shift_cols(a["o"][None], s, keep_rows=12)[0] for s in shifts]
    return out


allobs, meta = [], []
for j, a in enumerate(items):
    for t, vv in variants(a).items():
        for o in vv:
            allobs.append(o)
            meta.append((j, t))
allobs = np.stack(allobs)
pre, q = run(allobs)
q0 = without(pre, q)
gA, g0A = HA[q.argmax(1)], HA[q0.argmax(1)]
p122 = pre[:, 122]
meta_j = np.array([m[0] for m in meta])
meta_t = np.array([m[1] for m in meta])
# exactness on the originals
for j, a in enumerate(items):
    k = np.flatnonzero((meta_j == j) & (meta_t == "orig"))[0]
    d = D[a["c"]]
    assert q[k].argmax() == d["Q_try4"][a["k"]].argmax(), "exactness check failed"
print("exact try4 greedy reproduced on every original row")
print("\nshare of perturbed variants with the intended outcome (TARGET/PAIRMIS: A released; others: A kept), "
      "with G1R / without G1R")
for kd in kinds:
    js = [j for j, a in enumerate(items) if a["kind"] == kd]
    if not js:
        continue
    for t in ("hud", "flash", "shift"):
        m = np.isin(meta_j, js) & (meta_t == t)
        if not m.any():
            continue
        if kd in ("TARGET", "PAIRMIS"):
            ok, ok0 = ~gA[m], ~g0A[m]
        else:
            ok, ok0 = gA[m], g0A[m]
        print(f"  {kd:8s} {t:5s} variants {m.sum():4d}: {ok.mean() * 100:5.1f}% / {ok0.mean() * 100:5.1f}%   "
              f"pre122 range {p122[m].min():6.2f} .. {p122[m].max():6.2f}")
print("\nper row (TARGET, NEXT, PAIRMIS, and every TO/KHOLD row that any variant delays or releases because of G1R):")
for j, a in enumerate(items):
    m = meta_j == j
    if a["kind"] in ("TARGET", "PAIRMIS"):
        bad = m & gA                     # A not released
        lost = m & ~gA & ~g0A            # released anyway without G1R
    else:
        bad = m & ~gA & g0A              # G1R removes A
        lost = None
    if a["kind"] in ("TARGET", "NEXT", "PAIRMIS") or bad.any():
        desc = " ".join(f"{t}:{p122[m & (meta_t == t)].min():.1f}-{p122[m & (meta_t == t)].max():.1f}"
                        for t in ("orig", "hud", "flash", "shift") if (m & (meta_t == t)).any())
        print(f"  {a['kind']:8s} c{a['c']} e{a['ep']:2d} s{a['st']:3d} x{a['x']:4d} pre122 {desc} | "
              f"{'not released' if a['kind'] in ('TARGET', 'PAIRMIS') else 'A removed by G1R'} in "
              f"{bad.sum()}/{m.sum()} variants: {[t for t in meta_t[bad]]}")
