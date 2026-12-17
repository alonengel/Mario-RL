"""Offline replay of a candidate against the step-2 network on every recorded observation of calls 0-3.
Exact forward() (mario_tool.forward) of the candidate; the step-2 reference is the exact cache (ll00_cache.py).
Reports, per call: changed greedy decisions (non-random rows; random rows separately), by zone and ground/air,
A-hold -> release and release -> hold flips, left -> non-left and non-left -> left flips, every change before x 950,
the first changed (non-random) decision of every game, and a list of pivotal decisions.
Usage: python work/analysis/lateleft/ll21_replay.py CAND.npz [--list]"""
import sys
from pathlib import Path

import numpy as np
import torch

from lllib import load, NAMES, LEFT, HOLDS_A, IS_LEFT, ZONES, zone_of, ZNAMES, ROOT
import mario_tool

cand = Path(sys.argv[1])
LIST = "--list" in sys.argv
w = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in np.load(cand).items()}
torch.set_num_threads(4)

# pivotal decisions: (call, ep, step, label)
PIV = [
    # step-2 braking over pipe 2 / gap 2-3 (must stay left)
    (2, 1, 71, "pipe-2 apex brake L+A"), (2, 9, 73, "pipe-2 apex brake L+A"), (2, 13, 68, "pipe-2 apex brake"),
    (2, 15, 65, "pipe-2 apex brake"), (2, 19, 68, "pipe-2 apex brake"), (2, 23, 74, "pipe-2 apex brake"),
    (2, 25, 62, "pipe-2 apex brake"), (2, 28, 70, "pipe-2 apex brake"), (2, 5, 86, "pipe-2 apex brake"),
    # start / G1 lefts where calls 2 and 3 first diverged
    (2, 11, 28, "start L+A (c2/c3 divergence)"), (2, 24, 27, "start L+B (c2/c3 divergence)"),
    (2, 0, 45, "G1 L+A (c2/c3 divergence)"), (2, 9, 47, "G1 L+A (c2/c3 divergence)"),
    # gap 3-4 descent lefts in call-2 deaths
    (2, 15, 123, "gap3-4 descent L+A (died 838)"), (2, 18, 129, "gap3-4 descent L+A (died 861)"),
    (2, 28, 118, "gap3-4 descent L+A (died 811)"), (2, 12, 226, "gap3-4 descent L+A (died 846)"),
    # pipe-4 crossing: first lefts
    (2, 1, 99, "pipe-4 top L+A (c2 e1 -> pit-1 F2 death)"), (2, 5, 114, "pipe-4 crossing L+A (e5 died pit 1)"),
    (2, 9, 101, "pipe-4 crossing L+A"), (2, 21, 148, "pipe-4 top L+A"), (2, 26, 179, "pipe-4 crossing L+A"),
    (2, 6, 162, "pipe-4 crossing L+A"), (2, 13, 103, "pipe-4 crossing L+A"), (2, 11, 333, "pipe-4 crossing L+A"),
    (2, 17, 149, "pipe-4 descent L+A"), (2, 24, 279, "pipe-4 crossing L+A"), (2, 3, 181, "pipe-4 descent L+A"),
    (2, 10, 191, "pipe-4 descent L+A"),
    # pit 1
    (2, 17, 160, "pit-1 descent L+A after random cut (died)"), (2, 17, 161, "pit-1 edge L+B (died)"),
    (2, 24, 291, "pit-1 apex L+A (passed)"), (0, 12, 256, "pit-1 apex L+A (passed)"), (3, 2, 155, "pit-1 apex L (s2)"),
    # block group
    (2, 3, 205, "block top L+A (died 1247)"), (2, 9, 137, "block top L+A (died 1244)"),
    (2, 13, 131, "block top L+A (died 1242)"), (2, 24, 306, "under block L+A jump (passed)"),
    (2, 26, 207, "block L+A (passed)"), (2, 21, 180, "block L+A (passed)"),
    # Goomba pair after pit 2 (left = the only jump)
    (2, 21, 201, "PAIR L+A jump from ground (passed!)"), (2, 6, 214, "PAIR noop (died)"),
    (2, 26, 228, "PAIR noop (died)"), (3, 2, 189, "PAIR s2 L+A jump (c3 died)"), (3, 15, 225, "PAIR s2 L+A jump"),
    (3, 6, 173, "PAIR s2 L+A"), (3, 23, 244, "PAIR s2 L+A"), (2, 24, 329, "PAIR air L+A (passed)"),
]

tot = {}
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, rows, q2 = d["tr"], d["z"], d["rows"], d["q2"]
    idx = __import__("util").stack_index(tr)
    qs = []
    with torch.no_grad():
        for s in range(0, len(rows), 1024):
            r = rows[s:s + 1024]
            q, _ = mario_tool.forward(w, torch.from_numpy(np.ascontiguousarray(tr["picture"][idx[r]])))
            qs.append(q.numpy())
    qc = np.concatenate(qs)
    g0, g1 = q2.argmax(1), qc.argmax(1)
    rnd = tr["random"][rows]
    x = tr["x_before"][rows]
    zz = zone_of(x)
    ch = g0 != g1
    chn = ch & ~rnd
    air = z["airborne"][rows].astype(bool)
    og = z["on_ground"][rows].astype(bool)
    a2r = chn & HOLDS_A[g0] & ~HOLDS_A[g1]
    r2a = chn & ~HOLDS_A[g0] & HOLDS_A[g1]
    l2n = chn & IS_LEFT[g0] & ~IS_LEFT[g1]
    n2l = chn & ~IS_LEFT[g0] & IS_LEFT[g1]
    print(f"\n=== call {call}: rows {len(rows)}, changed greedy decisions: non-random {int(chn.sum())}, "
          f"random rows {int((ch & rnd).sum())} | A-hold->release {int(a2r.sum())}, release->hold {int(r2a.sum())}, "
          f"left->non-left {int(l2n.sum())}, non-left->left {int(n2l.sum())} | before x 950: {int((chn & (x < 950)).sum())}"
          f" (before 898: {int((chn & (x < 898)).sum())})")
    line = []
    for zi, (zn, _, _) in enumerate(ZONES):
        m = chn & (zz == zi)
        if m.any():
            line.append(f"{zn}:{int(m.sum())}(air {int((m & air).sum())}, gnd {int((m & og).sum())})")
    print("  by zone: " + "  ".join(line))
    pairs = {}
    for a, b in zip(g0[chn], g1[chn]):
        pairs[f"{NAMES[a]}->{NAMES[b]}"] = pairs.get(f"{NAMES[a]}->{NAMES[b]}", 0) + 1
    print("  transitions: " + ", ".join(f"{k} {v}" for k, v in sorted(pairs.items(), key=lambda t: -t[1])))
    for k in ("chn", "a2r", "l2n", "n2l", "pre950"):
        pass
    tot[call] = dict(chn=int(chn.sum()), a2r=int(a2r.sum()), r2a=int(r2a.sum()), l2n=int(l2n.sum()),
                     n2l=int(n2l.sum()), pre950=int((chn & (x < 950)).sum()))
    if (chn & (x < 950)).any():
        print("  changes before x 950:")
        for p in np.flatnonzero(chn & (x < 950)):
            i = rows[p]
            print(f"    e{int(tr['episode'][i])} s{int(tr['step'][i])} x {int(x[p])} {ZNAMES[zz[p]]} "
                  f"{'air' if air[p] else ('gnd' if og[p] else '?')} {NAMES[g0[p]]}->{NAMES[g1[p]]}")
    # first changed decision per game
    print("  first changed (non-random) decision per game: ", end="")
    firsts = []
    for e in range(30):
        m = np.flatnonzero(chn & (tr["episode"][rows] == e))
        if len(m):
            p = m[0]
            i = rows[p]
            firsts.append(f"e{e}:s{int(tr['step'][i])}/x{int(x[p])}/{ZNAMES[zz[p]]}/{NAMES[g0[p]]}->{NAMES[g1[p]]}")
    print(f"{len(firsts)} games" + ("".join("\n    " + f for f in firsts) if firsts else ""))
    if LIST:
        print("  all changed non-random decisions:")
        for p in np.flatnonzero(chn):
            i = rows[p]
            print(f"    e{int(tr['episode'][i])} s{int(tr['step'][i])} x {int(x[p])} {ZNAMES[zz[p]]} "
                  f"{'air' if air[p] else ('gnd' if og[p] else '?')} feet {int(z['mario_row_bottom'][i])} "
                  f"{NAMES[g0[p]]}->{NAMES[g1[p]]} (new margin {qc[p].max() - np.sort(qc[p])[-2]:.2f})")
    d["qc"] = qc
    tot[f"d{call}"] = d

print("\n=== pivotal decisions (step-2 greedy -> candidate greedy; * = random row in the recording)")
for call, ep, step, label in PIV:
    d = tot[f"d{call}"]
    tr = d["tr"]
    i = np.flatnonzero((tr["episode"] == ep) & (tr["step"] == step))
    if not len(i):
        print(f"  c{call} e{ep} s{step}: not found")
        continue
    i = i[0]
    p = d["pos"][i]
    a, b = int(np.argmax(d["q2"][p])), int(np.argmax(d["qc"][p]))
    print(f"  c{call} e{ep:2d} s{step:3d} x {int(tr['x_before'][i]):4d} {label:44s} {NAMES[a]:>5s} -> {NAMES[b]:5s}"
          f" {'CHANGED' if a != b else 'same'}{'*' if tr['random'][i] else ''}")
print("\nsummary:", {c: tot[c] for c in (0, 1, 2, 3)})
