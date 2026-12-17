"""Offline replay of a candidate against a reference network (default: the step-2 network work/try2.npz) on the recorded
observations of calls 0, 1, 2 and 3 (exact mario_tool.forward computation: conv features once, then Linear 7 / 9 in
torch float32 for both networks).
Reports per call: changed greedy decisions on non-random rows by zone and state, A-hold->release and press flips,
left->non-left flips, all changed decisions (up to 60 per call) and, per game, the first changed decision (= where the
game would first diverge from the reference network's game in that call, if the reference network had played it;
for calls 2 the reference IS the network that played).
Usage: python work/analysis/critic/c21_replay.py CAND.npz [REF.npz]"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from crlib import ROOT, load, load_weights, obs_for, features, ZNAMES, SH, HA, HL, PROTECTED

cand_path = sys.argv[1]
ref_path = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "work" / "try2.npz")
wc, wr = load_weights(cand_path), load_weights(ref_path)
b = load_weights(ROOT / "base.npz")
assert all(wc[k].tobytes() == b[k].tobytes() for k in PROTECTED), "protected arrays differ from base"
assert all(wc[k].dtype == np.float32 for k in wc) and set(wc) == set(b)
print(f"candidate {cand_path}\nreference {ref_path}")
print("entries changed vs reference: " + str({k: int((wc[k] != wr[k]).sum()) for k in wc if (wc[k] != wr[k]).any()}))


def q_of(w, f):
    with torch.no_grad():
        h = F.relu(F.linear(f, torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"])))
        return F.linear(h, torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"])).numpy().astype(np.float64)


tot = {"changed": 0, "A_release": 0, "A_press": 0, "left_removed": 0, "left_added": 0}
for call in (0, 1, 2, 3):
    d = load(call)
    f = torch.from_numpy(features(wr, obs_for(d["tr"], d["rows"])))
    qr, qc = q_of(wr, f), q_of(wc, f)
    gr, gc = qr.argmax(1), qc.argmax(1)
    nr = ~d["random"]
    ch = (gr != gc) & nr
    rel = ch & HA[gr] & ~HA[gc]
    prs = ch & ~HA[gr] & HA[gc]
    lrm = ch & HL[gr] & ~HL[gc]
    lad = ch & ~HL[gr] & HL[gc]
    tot["changed"] += ch.sum()
    tot["A_release"] += rel.sum()
    tot["A_press"] += prs.sum()
    tot["left_removed"] += lrm.sum()
    tot["left_added"] += lad.sum()
    print(f"\n=== call {call}: {nr.sum()} non-random rows; changed {ch.sum()} | A-hold->release {rel.sum()} | "
          f"press added {prs.sum()} | left->non-left {lrm.sum()} | non-left->left {lad.sum()}")
    zc = np.bincount(d["zone"][ch], minlength=len(ZNAMES))
    print("   by zone: " + " ".join(f"{ZNAMES[z]}:{n}" for z, n in enumerate(zc) if n))
    st = np.where(d["on_ground"], "gnd", np.where(d["ascending"], "asc", np.where(d["descending"], "desc", "air")))
    for i in np.flatnonzero(ch)[:60]:
        apr = qr[i, HA].max() - qr[i, ~HA].max()
        apc = qc[i, HA].max() - qc[i, ~HA].max()
        print(f"   ep{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} {st[i]:4s} "
              f"feet{d['mario_row_bottom'][i]:3d} prevA{d['a_held_prev'][i]:2d} {SH[gr[i]]:>3s}->{SH[gc[i]]:<3s} "
              f"aPref {apr:+6.2f}->{apc:+6.2f} pre139 {0:1d}" if False else
              f"   ep{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} {st[i]:4s} "
              f"feet{d['mario_row_bottom'][i]:3d} prevA{d['a_held_prev'][i]:2d} {SH[gr[i]]:>3s}->{SH[gc[i]]:<3s} "
              f"aPref {apr:+6.2f}->{apc:+6.2f} took {SH[d['action'][i]]} epmax {d['ep_max'][i]}")
    if ch.sum() > 60:
        print(f"   ... {ch.sum() - 60} more")
    firsts = []
    for ep in range(30):
        m = np.flatnonzero((d["episode"] == ep) & ch)
        if len(m):
            i = m[0]
            firsts.append(f"ep{ep}:s{d['step'][i]}/x{d['x_before'][i]}/{ZNAMES[d['zone'][i]]}/{SH[gr[i]]}->{SH[gc[i]]}"
                          f"(max {d['ep_max'][i]})")
    print("   first changed decision per game: " + ("; ".join(firsts) if firsts else "none"))
print(f"\nTOTAL calls 0-3: {tot}")
