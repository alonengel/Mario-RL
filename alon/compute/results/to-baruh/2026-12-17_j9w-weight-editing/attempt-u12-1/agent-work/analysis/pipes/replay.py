"""Offline replay of candidate edits on the recorded observations of a call.
Usage: python replay.py CALL CAND [CAND ...]      (CAND names from candidates.py; 'list' to list them)

For every valid row (all 4 pictures recorded) the edited network's greedy action is compared with the base
network's greedy action (both recomputed exactly with forward()). Reported per state category:
  rows, greedy action changed, nonA->A flips, A->nonA flips, and changes involving R+A+B.
Categories (a row is in the first category that matches):
  EPa   early ascent towards a tall pipe: take-off+1..+3 (A held since take-off), ground take-off with
        x0 in [640,722) or [820,898)
  P34air  other airborne rows with x in [640,722) or [820,898)
  P34gnd  on-ground rows with x in [640,716) or [820,892)
  BASE    on ground at x 715..723 / 890..899
  STUCK   qmax < 5 (base network)
  G1      x in [200,330) (first Goomba area)
  AIR     other airborne
  GND     other
Also prints the pivotal decisions (release decisions of the pipe-3/4 jumps) before/after."""
import sys
import numpy as np
from common import load, base, obs_for, valid_rows, qh, HOLDS_A, SHORT, HERE
import candidates

call = int(sys.argv[1])
names = sys.argv[2:]
if names == ["list"]:
    for k, (desc, _) in candidates.CANDS.items():
        print(f"{k}: {desc}")
    sys.exit()
res, tr, z = load(call)
rows = valid_rows(tr)
cache = HERE / f"replay_base_{call:03d}.npz"
w0 = base()
if cache.exists():
    c = np.load(cache)
    Q0, H0 = c["Q"], c["H"]
else:
    obs = obs_for(tr, rows)
    Q0, H0 = qh(w0, obs)
    np.savez_compressed(cache, Q=Q0, H=H0)
g0 = Q0.argmax(1)
K = dict(np.load(HERE / f"ksince_{call:03d}.npz"))
xb = tr["x_before"][rows]
og = z["on_ground"][rows].astype(bool)
ks, x0 = K["ksince"][rows], K["x0"][rows]
row0 = K["row0"][rows]
qmax0 = z["qmax"][rows]
pz = ((x0 >= 640) & (x0 < 722)) | ((x0 >= 820) & (x0 < 898))
inz_air = ((xb >= 640) & (xb < 722)) | ((xb >= 820) & (xb < 898))
inz_gnd = ((xb >= 640) & (xb < 716)) | ((xb >= 820) & (xb < 892))
basex = ((xb >= 715) & (xb <= 723)) | ((xb >= 890) & (xb <= 899))
cat = np.full(len(rows), "GND", dtype=object)
conds = [("EPa", (ks >= 1) & (ks <= 3) & pz & (row0 >= 66)),
         ("P34air", ~og & inz_air), ("P34gnd", og & inz_gnd), ("BASE", og & basex),
         ("STUCK", qmax0 < 5), ("G1", (xb >= 200) & (xb < 330)), ("AIR", ~og)]
assigned = np.zeros(len(rows), bool)
for nm, m in conds:
    sel = m & ~assigned
    cat[sel] = nm
    assigned |= sel
CATS = ["EPa", "P34air", "P34gnd", "BASE", "STUCK", "G1", "AIR", "GND"]
rnd = tr["random"][rows]

# pivotal decisions: take-off+1..+3 of pipe-3/4 run-up jumps (from the jumps table)
J = dict(np.load(HERE / f"jumps_{call:03d}.npz"))
piv = []
for t in range(len(J["i"])):
    if J["pipe"][t] in ("p3", "p4") and J["row0"][t] >= 66 and J["outcome"][t] in ("blocked", "cleared", "died") \
            and ((640 <= J["x0"][t] < 722) or (820 <= J["x0"][t] < 898)):
        for k in (1, 2, 3):
            i = J["i"][t] + k
            p = np.searchsorted(rows, i)
            if p < len(rows) and rows[p] == i and tr["episode"][i] == J["ep"][t]:
                piv.append((p, J["ep"][t], tr["step"][i], k, J["outcome"][t], J["n_hold"][t]))

for name in names:
    if name.endswith(".npz"):  # a saved weight file (path relative to the packet root or absolute)
        from util import load_weights, ROOT
        from pathlib import Path
        pth = Path(name) if Path(name).is_absolute() else ROOT / name
        desc, w1 = f"file {pth}", load_weights(pth)
    else:
        desc, make = candidates.CANDS[name]
        w1 = make(base())
    obs = obs_for(tr, rows) if candidates.needs_forward(w1, w0) else None
    if obs is None:
        H1 = H0
        Q1 = H1.astype(np.float64) @ w1["9.weight"].T.astype(np.float64) + w1["9.bias"].astype(np.float64)
    else:
        Q1, H1 = qh(w1, obs)
    g1 = Q1.argmax(1)
    ch = g1 != g0
    print(f"\n=== {name}: {desc}")
    print(f"  all rows {len(rows)}: greedy changed {ch.sum()} ({ch.mean()*100:.1f}%)  nonA->A {(~HOLDS_A[g0] & HOLDS_A[g1]).sum()}  A->nonA {(HOLDS_A[g0] & ~HOLDS_A[g1]).sum()}")
    print("  category   rows  changed  nonA->A  A->nonA  ->RAB  RAB->  | greedy-A frac before -> after")
    for c_ in CATS:
        m = cat == c_
        a = (ch & m).sum()
        print(f"  {c_:7s} {m.sum():6d} {a:7d} {(m & ~HOLDS_A[g0] & HOLDS_A[g1]).sum():7d} {(m & HOLDS_A[g0] & ~HOLDS_A[g1]).sum():7d}"
              f" {(m & ch & (g1 == 4)).sum():6d} {(m & ch & (g0 == 4)).sum():6d}  | {HOLDS_A[g0][m].mean():.2f} -> {HOLDS_A[g1][m].mean():.2f}")
    # transitions summary in EPa and P34gnd and G1
    for c_ in ("EPa", "P34gnd", "G1", "BASE", "AIR", "GND"):
        m = (cat == c_) & ch
        if m.any():
            pairs = {}
            for a0, a1 in zip(g0[m], g1[m]):
                pairs[(a0, a1)] = pairs.get((a0, a1), 0) + 1
            top = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
            print(f"   {c_} changes: " + ", ".join(f"{SHORT[a]}->{SHORT[b]}:{n}" for (a, b), n in top))
    print("  pivotal decisions (pipe-3/4 run-up jumps, take-off+k): ep step k outcome hold | base greedy -> new greedy (new A-pref)")
    for p, e, s, k, outc, h in piv:
        q1 = Q1[p]
        apref1 = q1[HOLDS_A].max() - q1[~HOLDS_A].max()
        apref0 = Q0[p][HOLDS_A].max() - Q0[p][~HOLDS_A].max()
        flag = "" if HOLDS_A[g0[p]] == HOLDS_A[g1[p]] else ("  <-- now holds A" if HOLDS_A[g1[p]] else "  <-- now releases A")
        if k <= h + 1:
            print(f"    ep {e:2d} s {s:4d} k{k} {outc:8s} hold {h:2d} | {SHORT[g0[p]]:3s}({apref0:+.2f}) -> {SHORT[g1[p]]:3s}({apref1:+.2f}){'  [random row]' if rnd[p] else ''}{flag}")
