"""Offline replay of a candidate against a reference network (default: step 2 = work/try2.npz) on the recorded
observations of calls 0-3 (exact mario_tool.forward via util.qh on every row whose 4 pictures are recorded).
Nothing is played. A 'changed decision' = the greedy action differs (non-random rows; random rows are listed apart
because the game takes the random action anyway).

Reports, per call:
  * changed decisions by situation (x zone x ground/air; plus the gap-2-3 situations APEX23 / take-off / top / base);
  * A-hold -> release flips and release -> A flips; Left -> non-Left and non-Left -> Left flips;
  * pivotal decisions: the apex brakes (try2 Left at APEX23 rows) and, for call 3, the decisions where try2 would
    brake but try3a (recorded) did not; the greedy Left decisions in the last 10 decisions of every call-2 death;
  * the first changed decision of every game (step, x, state, reference -> candidate) against the reference, and for
    call 3 also against the recorded try3a play (where the candidate's own game would leave call 3's trajectory).
Usage: python work/analysis/gap23/g20_replay.py CAND.npz [REF.npz] [--list N]"""
import sys
import numpy as np
from g23lib import load, HERE, ROOT, SHORT, HOLDS_A, HOLDS_L, vstate, load_weights, qh, obs_for

args = sys.argv[1:]
nlist = 0
if "--list" in args:
    k = args.index("--list")
    nlist = int(args[k + 1])
    args = args[:k] + args[k + 2:]
cand_path = args[0]
ref_path = args[1] if len(args) > 1 else "work/try2.npz"
wc = load_weights(ROOT / cand_path)
ref_is_try2 = ref_path.replace("\\", "/").endswith("work/try2.npz")
wr = None if ref_is_try2 else load_weights(ROOT / ref_path)
A = dict(np.load(HERE / "apex_sets.npz"))
ZONES = [(0, 200, "start"), (200, 420, "G1"), (420, 586, "p1-p2"), (586, 641, "p2"), (641, 736, "gap23"),
         (736, 900, "p3-p4"), (900, 1150, "pit1"), (1150, 1300, "blocks"), (1300, 1450, "pit2"), (1450, 9999, "late")]


def zone(x):
    for lo, hi, nm in ZONES:
        if lo <= x < hi:
            return nm
    return "?"


print(f"candidate {cand_path} vs reference {ref_path}")
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows = c["rows"]
    obs = obs_for(tr, rows)
    qc, hc = qh(wc, obs)
    if ref_is_try2:
        qr = c["q"].astype(np.float32)
    else:
        qr, _ = qh(wr, obs)
    gc, gr = qc.argmax(1), qr.argmax(1)
    rnd = tr["random"][rows]
    x = tr["x_before"][rows]
    gnd = z["on_ground"][rows].astype(bool)
    ep, st = tr["episode"][rows], tr["step"][rows]
    apex = A[f"apex_{call}"][rows]
    ch = (gc != gr) & ~rnd
    print(f"\n===== call {call}: {len(rows)} valid rows, greedy changed on {ch.sum()} non-random rows "
          f"(+{((gc != gr) & rnd).sum()} random rows, no effect); new units 11/12/13 active in "
          f"{(hc[:, 11] > 0).sum()}/{(hc[:, 12] > 0).sum()}/{(hc[:, 13] > 0).sum()} rows")
    aflip = ch & HOLDS_A[gr] & ~HOLDS_A[gc]
    pflip = ch & ~HOLDS_A[gr] & HOLDS_A[gc]
    lflip = ch & HOLDS_L[gr] & ~HOLDS_L[gc]
    nlflip = ch & ~HOLDS_L[gr] & HOLDS_L[gc]
    print(f"  A-hold -> release {aflip.sum()}, release -> A {pflip.sum()}, Left -> non-Left {lflip.sum()}, non-Left -> Left {nlflip.sum()}")
    print("  by zone (changed: air/ground | A->rel | rel->A | L->nonL | nonL->L):")
    for lo, hi, nm in ZONES:
        m = (x >= lo) & (x < hi)
        if not (ch & m).any():
            continue
        print(f"    {nm:7s} {(ch & m).sum():4d}: {(ch & m & ~gnd).sum():4d}/{(ch & m & gnd).sum():4d} | {(aflip & m).sum():3d} | "
              f"{(pflip & m).sum():3d} | {(lflip & m).sum():4d} | {(nlflip & m).sum():3d}")
    # apex brakes
    br = apex & ~rnd & HOLDS_L[gr]
    print(f"  APEX23 rows {apex.sum()}: reference brakes (Left) on {br.sum()}, candidate keeps Left on {(br & HOLDS_L[gc]).sum()}; "
          f"candidate Left on {(apex & ~rnd & HOLDS_L[gc]).sum()} apex rows in total")
    if call == 3:
        rec = tr["action"][rows]
        restored = apex & ~rnd & HOLDS_L[gc] & ~HOLDS_L[rec]
        print(f"  call 3 (played by try3a): apex rows where the candidate brakes but try3a did not: {restored.sum()} in games "
              f"{sorted(set(ep[restored].tolist()))}")
    if call == 2:
        piv = []
        for e in range(30):
            m = np.flatnonzero(ep == e)
            last = m[-10:]
            for k in last:
                if HOLDS_L[gr[k]] and not rnd[k]:
                    piv.append((e, st[k], x[k], SHORT[gr[k]], SHORT[gc[k]]))
        kept = sum(1 for p in piv if p[4] in ("L", "LA", "LB", "LAB"))
        print(f"  call-2 deaths: greedy Left decisions in the last 10 decisions: {len(piv)}; still Left under the candidate: {kept}")
        print("    " + "; ".join(f"e{p[0]} s{p[1]} x{p[2]} {p[3]}->{p[4]}" for p in piv))
    # first changed decision per game
    print("  first changed decision per game (vs reference):")
    out = []
    for e in range(30):
        m = np.flatnonzero((ep == e) & ch)
        if len(m) == 0:
            out.append(f"e{e}:-")
            continue
        k = m[0]
        i = rows[k]
        out.append(f"e{e}:s{st[k]} x{x[k]}({zone(x[k])}) ft{z['mario_row_bottom'][i]}{vstate(z, i)} {SHORT[gr[k]]}->{SHORT[gc[k]]}")
    for j in range(0, 30, 3):
        print("    " + " | ".join(out[j:j + 3]))
    if call == 3:
        rec = tr["action"][rows]
        chr_ = (gc != rec) & ~rnd
        print("  call 3: first decision where the candidate leaves the recorded try3a play:")
        out = []
        for e in range(30):
            m = np.flatnonzero((ep == e) & chr_)
            if len(m) == 0:
                out.append(f"e{e}:-")
                continue
            k = m[0]
            i = rows[k]
            out.append(f"e{e}:s{st[k]} x{x[k]}({zone(x[k])}) ft{z['mario_row_bottom'][i]}{vstate(z, i)} {SHORT[rec[k]]}->{SHORT[gc[k]]}")
        for j in range(0, 30, 3):
            print("    " + " | ".join(out[j:j + 3]))
    if nlist:
        print(f"  changed decisions (first {nlist}) in x 420-736:")
        n = 0
        for k in np.flatnonzero(ch & (x >= 420) & (x < 736)):
            i = rows[k]
            print(f"    e{ep[k]} s{st[k]} x{x[k]} ft{z['mario_row_bottom'][i]}{vstate(z, i)} {SHORT[gr[k]]}->{SHORT[gc[k]]} "
                  f"apex {int(apex[k])} h329 {max(c['pre'][k, 329], 0):.1f}")
            n += 1
            if n >= nlist:
                break
