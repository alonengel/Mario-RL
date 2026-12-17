"""Offline replay of a candidate against a reference (default: step 3 = work/try3.npz) on the recorded observations of
calls 0-4 (exact mario_tool.forward via util.qh on every row whose 4 pictures are recorded). Nothing is played.
Per call: changed greedy decisions (non-random rows; random rows listed apart) by zone and state; A-hold -> release flips
(split by ascending / other), release -> A flips, Left -> non-Left and non-Left -> Left flips; pivots of the step-1/2/3
units (rows where removing a unit's contribution from the reference changes its greedy action: C1 u0, T2 u1, T3 u2,
E4 u4, T1 u7, T4 u10, E1 = 0.2 x h367, E122 = 0.6 x h122) kept or changed; for call 4 (played by step 3) the first
changed decision of every game.
Usage: python work/analysis/critic2/k28_replay.py CAND.npz [REF.npz]"""
import sys

import numpy as np

from k00_lib import load, load_weights, qh, obs_for, ROOT, SH, HA, HL, ZNAMES, state_str, check_protected

cand = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else "work/try3.npz"
wc = load_weights(ROOT / cand)
wr = load_weights(ROOT / ref)
wb = load_weights(ROOT / "base.npz")
print(f"candidate {cand} vs reference {ref}; protected arrays identical to base: {check_protected(wc, wb)}; "
      f"all float32: {all(v.dtype == np.float32 for v in wc.values())}")
for k in wr:
    nd = int((wc[k] != wr[k]).sum())
    if nd:
        print(f"   {k}: {nd} entries differ from the reference")
W9r = wr["9.weight"].astype(np.float64)
for call in range(5):
    d = load(call)
    obs = obs_for(d["tr"], d["rows"])
    qc, hc = qh(wc, obs)
    if ref.replace("\\", "/").endswith("work/try3.npz"):
        qr = d["Q_try3"]
        hr = np.maximum(d["pre3"], 0)
    else:
        qr, hr = qh(wr, obs)
    qc, qr, hr = qc.astype(np.float64), qr.astype(np.float64), hr.astype(np.float64)
    gc, gr = qc.argmax(1), qr.argmax(1)
    nr = ~d["random"]
    ch = (gc != gr) & nr
    asc = d["ascending"].astype(bool)
    print(f"\n===== call {call}: {len(gr)} rows; changed {ch.sum()} non-random (+{((gc != gr) & ~nr).sum()} random)")
    print(f"   A-hold -> release {int((ch & HA[gr] & ~HA[gc]).sum())} (ascending {int((ch & HA[gr] & ~HA[gc] & asc).sum())}), "
          f"release -> A {int((ch & ~HA[gr] & HA[gc]).sum())}, Left -> non-Left {int((ch & HL[gr] & ~HL[gc]).sum())}, "
          f"non-Left -> Left {int((ch & ~HL[gr] & HL[gc]).sum())}")
    zc = {}
    for i in np.flatnonzero(ch):
        key = f"{ZNAMES[d['zone'][i]]}/{state_str(d, i)}"
        zc[key] = zc.get(key, 0) + 1
    print(f"   by zone/state: {dict(sorted(zc.items()))}")
    # pivots of the reference's edited units
    piv = {}
    for nm, u in (("C1", 0), ("T2", 1), ("T3", 2), ("E4", 4), ("T1", 7), ("T4", 10)):
        piv[nm] = ((qr - hr[:, [u]] * W9r[:, u][None, :]).argmax(1) != gr) & nr
    t = np.zeros_like(qr)
    t[:, 2] = 0.20 * hr[:, 367]
    piv["E1"] = ((qr - t).argmax(1) != gr) & nr
    t = np.zeros_like(qr)
    t[:, 5] = 0.6 * hr[:, 122]
    piv["E122"] = ((qr - t).argmax(1) != gr) & nr
    print("   pivots kept / total: " + ", ".join(f"{k} {int((v & ~ch).sum())}/{int(v.sum())}" for k, v in piv.items()))
    if call == 4:
        print("   first changed non-random decision per game (call 4 = step 3's own play):")
        for ep in range(30):
            m = np.flatnonzero((d["episode"] == ep) & ch)
            if len(m):
                i = m[0]
                print(f"      e{ep:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} {state_str(d, i):4s} "
                      f"ft{d['mario_row_bottom'][i]:3d} Ap{d['a_held_prev'][i]:2d} {SH[gr[i]]} -> {SH[gc[i]]} "
                      f"(game max x {d['ep_max'][i]})")
        print(f"      games unchanged: {[e for e in range(30) if not (ch & (d['episode'] == e)).any()]}")
