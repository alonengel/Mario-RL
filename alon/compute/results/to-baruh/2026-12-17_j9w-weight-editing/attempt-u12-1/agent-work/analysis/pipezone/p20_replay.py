"""Offline replay of candidate networks against the step-1 network (work/try1.npz) on BOTH calls' recorded observations
(exact forward() on every row whose 4 pictures are recorded).
For each candidate: greedy changes by situation and call (changed / nonA->A / A->nonA), the first changed (non-random)
decision of every game and whether it comes before the game's max x, and the named pivotal decisions.
Usage: python p20_replay.py FILE.npz [FILE.npz ...]   (paths relative to the packet root)"""
import sys
import numpy as np
from pzc import load, HERE, ROOT, SHORT, HOLDS_A, HOLDS_L, qh, obs_for, load_weights, apref

# named decisions: (call, ep, step, wish, note); wish: 'A' = should hold/press A, 'nonA' = should not, 'R' = a right action
PIVOTS = [
    (1, 5, 215, "A", "pipe-4 standing jump k1, try1 RB cut the jump"),
    (1, 5, 236, "A", "pipe-4 standing jump k1, try1 RB cut the jump"),
    (1, 21, 139, "A", "pipe-4 standing jump k3, try1 RB cut the jump (game then died at the base)"),
    (1, 23, 100, "R", "first LAB back-off from the pipe-4 base (walked into the Goomba)"),
    (1, 23, 101, "R", "LAB back-off"),
    (1, 23, 102, "R", "LAB back-off"),
    (1, 4, 135, "R", "LAB back-off from the pipe-4 base"),
    (1, 17, 111, "R", "LAB on arrival at the pipe-4 base"),
    (1, 21, 125, "R", "LAB on arrival at the pipe-4 base"),
    (0, 1, 78, "A", "C1 pivot: pipe-3 run-up k1 (must keep A)"),
    (0, 13, 75, "A", "C1 pivot: pipe-3 run-up k1 (must keep A)"),
    (0, 23, 81, "A", "C1 pivot: pipe-3 run-up k1 (must keep A)"),
    (0, 17, 89, "A", "C1 pivot: pipe-3 run-up k3 (must keep A)"),
    (0, 24, 80, "A", "C1 pivot: pipe-3 run-up k3 (must keep A)"),
    (0, 5, 175, "A", "C1 pivot: pipe-4 run-up k1 (must keep A)"),
    (0, 20, 103, "nonA", "productive pre-landing release in gap 2-3 (C1 already suppresses it)"),
    (1, 17, 70, "nonA", "policy RB release at the pipe-2 base -> quick base jump (keep)"),
    (1, 20, 80, "nonA", "policy RB release at the pipe-2 base (keep)"),
]

calls = {}
for call in (0, 1):
    res, tr, z = load(call)
    c = np.load(HERE / f"cache_{call:03d}.npz")
    rows = c["rows"]
    xb = tr["x_before"][rows]
    og = z["on_ground"][rows].astype(bool)
    rb = z["mario_row_bottom"][rows]
    q0 = c["Q_try1"]
    cat = np.full(len(rows), "OTHER", dtype=object)
    conds = [
        ("G1", (xb >= 200) & (xb < 330)),
        ("P2BASE", og & (xb >= 584) & (xb <= 594) & (rb >= 66)),
        ("P2TOP", (xb >= 600) & (xb <= 645) & (rb <= 58) & (rb >= 0) & (q0.max(1) >= 5)),
        ("P3BASE", og & (xb >= 712) & (xb <= 723) & (rb >= 66)),
        ("P4BASE", og & (xb >= 886) & (xb <= 899) & (rb >= 66)),
        ("GAP23air", ~og & (xb >= 640) & (xb <= 723)),
        ("GAP23gnd", og & (xb >= 640) & (xb < 712)),
        ("GAP34air", ~og & (xb >= 770) & (xb <= 899)),
        ("GAP34gnd", og & (xb >= 770) & (xb < 886)),
        ("STUCKoth", q0.max(1) < 5),
        ("RUN330-600", (xb >= 330) & (xb < 600)),
        ("P3TOP", (xb >= 724) & (xb < 770)),
        ("BEYOND", xb >= 900),
    ]
    done = np.zeros(len(rows), bool)
    for nm, m in conds:
        s = m & ~done
        cat[s] = nm
        done |= s
    calls[call] = dict(res=res, tr=tr, z=z, rows=rows, q0=q0, cat=cat, obs=None)
CATS = ["G1", "RUN330-600", "P2BASE", "P2TOP", "GAP23air", "GAP23gnd", "P3BASE", "P3TOP", "GAP34air", "GAP34gnd",
        "P4BASE", "STUCKoth", "BEYOND", "OTHER"]

for path in sys.argv[1:]:
    w = load_weights(ROOT / path)
    print(f"\n################ {path}")
    t = load_weights(ROOT / "work" / "try1.npz")
    for k in w:
        d = np.flatnonzero(w[k].ravel() != t[k].ravel())
        if d.size:
            print(f"  differs from try1 in {k}: {d.size} entries")
    out = {}
    for call, C in calls.items():
        if C["obs"] is None:
            C["obs"] = obs_for(C["tr"], C["rows"])
        q1, _ = qh(w, C["obs"])
        out[call] = q1
        g0, g1 = C["q0"].argmax(1), q1.argmax(1)
        ch = g0 != g1
        rnd = C["tr"]["random"][C["rows"]]
        print(f"  call {call}: rows {len(g0)}, greedy changed {ch.sum()} ({ch.mean()*100:.2f}%), nonA->A {(ch & ~HOLDS_A[g0] & HOLDS_A[g1]).sum()},"
              f" A->nonA {(ch & HOLDS_A[g0] & ~HOLDS_A[g1]).sum()}, left->right {(ch & HOLDS_L[g0] & ~HOLDS_L[g1]).sum()}")
        line = "    " + " ".join(f"{c_}:{(ch & (C['cat'] == c_)).sum()}/{(C['cat'] == c_).sum()}" for c_ in CATS)
        print(line)
        flips = [c_ for c_ in CATS if (ch & (C['cat'] == c_) & (HOLDS_A[g0] != HOLDS_A[g1])).any()]
        if flips:
            print("    A-status flips by situation: " + ", ".join(
                f"{c_} (+A {(ch & (C['cat'] == c_) & ~HOLDS_A[g0] & HOLDS_A[g1]).sum()}, -A {(ch & (C['cat'] == c_) & HOLDS_A[g0] & ~HOLDS_A[g1]).sum()})" for c_ in flips))
        pairs = {}
        for a0, a1 in zip(g0[ch], g1[ch]):
            pairs[(a0, a1)] = pairs.get((a0, a1), 0) + 1
        print("    transitions: " + ", ".join(f"{SHORT[a]}->{SHORT[b]}:{k}" for (a, b), k in sorted(pairs.items(), key=lambda kv: -kv[1])[:10]))
        # first changed non-random decision per game
        ep = C["tr"]["episode"][C["rows"]]
        st = C["tr"]["step"][C["rows"]]
        xs = C["tr"]["x_before"][C["rows"]]
        fc = []
        for e in range(30):
            mm = np.flatnonzero((ep == e) & ch & ~rnd)
            if mm.size:
                p = mm[0]
                before = xs[p] < C["res"]["episodes"][e]["max_x"]
                fc.append(f"{e}:s{st[p]}x{xs[p]}{C['cat'][p]}{SHORT[g0[p]]}->{SHORT[g1[p]]}{'!' if before else ''}")
        print("    first change per game (! = before the game's max x): " + " ".join(fc))
    print("  pivotal decisions (try1 -> candidate):")
    for call, e, s, wish, note in PIVOTS:
        C = calls[call]
        idx = np.flatnonzero((C["tr"]["episode"][C["rows"]] == e) & (C["tr"]["step"][C["rows"]] == s))
        if not idx.size:
            print(f"    c{call} ep{e} s{s}: (no full stack)")
            continue
        p = idx[0]
        a0, a1 = int(C["q0"][p].argmax()), int(out[call][p].argmax())
        ok = {"A": HOLDS_A[a1], "nonA": not HOLDS_A[a1], "R": a1 in (1, 2, 3, 4)}[wish]
        print(f"    c{call} ep{e:2d} s{s:4d} want {wish:4s}: {SHORT[a0]:3s}(aP {apref(C['q0'][p])[0]:+.2f}) -> {SHORT[a1]:3s}(aP {apref(out[call][p])[0]:+.2f}) {'OK' if ok else '--'}  {note}")
