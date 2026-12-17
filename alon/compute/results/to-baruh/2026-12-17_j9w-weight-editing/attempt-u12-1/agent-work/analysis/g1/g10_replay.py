"""Offline replay of candidate networks against the step-1 network (work/try1.npz) on the recorded observations of
calls 0 and 1 (exact forward() semantics; see g1lib.forward_q and the exactness check printed first).
For each call: greedy changes by situation, A-status flips, the G1-death games' changed decisions (x < 330),
the first changed non-random decision of every episode (with x relative to the episode's max x), and a list of
changes at x >= 330 (outside the first-Goomba area).
Usage: python work/analysis/g1/g10_replay.py FILE.npz [FILE.npz ...] [--calls 0,1] [--list N] [--quiet]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import (load_call_data, forward_q, exact_check, situations, apref, try1, load_weights, ROOT, HA, SH,  # noqa: E402
                   G1_DEATHS)

args = sys.argv[1:]
calls, nlist, quiet = [0, 1], 40, False
if "--calls" in args:
    k = args.index("--calls"); calls = [int(c) for c in args[k + 1].split(",")]; args = args[:k] + args[k + 2:]
if "--list" in args:
    k = args.index("--list"); nlist = int(args[k + 1]); args = args[:k] + args[k + 2:]
if "--quiet" in args:
    quiet = True; args.remove("--quiet")
w0 = try1()


def posture(d, i):
    if d["on_ground"][i]:
        return "G"
    return "^" if d["ascending"][i] else ("v" if d["descending"][i] else "-")


for f in args:
    p = Path(f) if Path(f).is_absolute() else ROOT / f
    w = load_weights(p)
    print(f"\n################ {p.name}")
    for call in calls:
        d = load_call_data(call)
        err = exact_check(w, d)
        q1, _ = forward_q(w, d, w0)
        g0, g1 = d["g1"], q1.argmax(1)
        ch = g0 != g1
        a2n = HA[g0] & ~HA[g1]
        n2a = ~HA[g0] & HA[g1]
        rnd = d["random"].astype(bool)
        ap0, ap1 = apref(d["Q1"]), apref(q1)
        print(f"=== call {call}: exactness max|dQ| {err:.1e}; changed {ch.sum()} of {len(g0)} ({ch.mean()*100:.2f}%),"
              f" A->noA {a2n.sum()}, noA->A {n2a.sum()} (non-random rows: changed {(ch & ~rnd).sum()})")
        for name, m in situations(d).items():
            m = m & ~rnd
            if m.sum():
                print(f"  {name:26s} n {m.sum():5d}  changed {ch[m].sum():4d} ({ch[m].mean()*100:5.1f}%)  A->noA {a2n[m].sum():4d}  noA->A {n2a[m].sum():4d}")
        if quiet:
            continue
        x, ep, st = d["x_before"], d["episode"], d["step"]
        print("  G1-death games, changed decisions at x < 330 (try1 greedy -> new greedy, aPref before/after):")
        for e in G1_DEATHS:
            idx = np.flatnonzero((ep == e) & (x < 330) & ch)
            s = "; ".join(f"s{st[i]} x{x[i]} {posture(d, i)}{d['mario_row_bottom'][i]} {SH[g0[i]]}->{SH[g1[i]]}"
                          f" ({ap0[i]:+.1f}/{ap1[i]:+.1f}){'*' if rnd[i] else ''}" for i in idx)
            print(f"    ep {e:2d}: {s if s else 'no change'}")
        print("  first changed non-random decision per episode (x, step, posture, change, aPref before/after, episode max x):")
        for e in range(30):
            idx = np.flatnonzero((ep == e) & ch & ~rnd)
            mx = d["res"]["episodes"][e]["max_x"]
            if len(idx) == 0:
                print(f"    ep {e:2d}: none (max {mx})")
                continue
            i = idx[0]
            when = "AFTER max" if d["step"][i] > 0 and x[i] >= mx else "before max"
            print(f"    ep {e:2d}: s{st[i]:4d} x{x[i]:5d} {posture(d, i)}{d['mario_row_bottom'][i]:3d} a_prev {d['a_held_prev'][i]:2d}"
                  f" {SH[g0[i]]}->{SH[g1[i]]} ({ap0[i]:+.2f}/{ap1[i]:+.2f}) | max {mx} ({when}); changes in ep: {len(idx)}")
        idx = np.flatnonzero(ch & ~rnd & (x >= 330))
        print(f"  changes at x >= 330 (non-random): {len(idx)}; first {min(nlist, len(idx))}:")
        for i in idx[:nlist]:
            print(f"    ep {ep[i]:2d} s{st[i]:4d} x{x[i]:5d} {posture(d, i)}{d['mario_row_bottom'][i]:3d} a_prev {d['a_held_prev'][i]:2d}"
                  f" {SH[g0[i]]}->{SH[g1[i]]} ({ap0[i]:+.2f}/{ap1[i]:+.2f}) qmax {d['Q1'][i].max():.1f}")
