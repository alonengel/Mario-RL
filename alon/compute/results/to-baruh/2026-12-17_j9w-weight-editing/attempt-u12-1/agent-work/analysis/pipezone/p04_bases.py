"""E1 at the pipe bases: every visit of a call to a pipe base (on the ground, blocked, x in the base window),
how long Mario stayed, what the network chose there, the random releases, the base jumps and their outcome,
back-offs to the left, and how the visit ended.
Usage: python p04_bases.py CALL"""
import sys
import numpy as np
from pzc import load, SHORT, HOLDS_A, HOLDS_L, HOLDS_R, HERE

call = int(sys.argv[1])
res, tr, z = load(call)
c = np.load(HERE / f"cache_{call:03d}.npz")
pos = {r: k for k, r in enumerate(c["rows"])}
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"].astype(int), tr["action"], tr["random"]
BASES = [("p2", 586, 594), ("p3", 714, 723), ("p4", 890, 899)]
TOPROW = {"p2": 56, "p3": 50, "p4": 50}
n = len(ep)
for e in range(30):
    m = np.flatnonzero(ep == e)
    r = res["episodes"][e]
    lines = []
    for name, lo, hi in BASES:
        inb = (xb[m] >= lo) & (xb[m] <= hi) & (z["mario_row_bottom"][m] >= 66)
        if not inb.any():
            continue
        # visits: maximal runs of rows within the window (allow gaps of <= 2 rows off-window, e.g. hops)
        idx = np.flatnonzero(inb)
        runs, cur = [], [idx[0]]
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a <= 3:
                cur.append(b)
            else:
                runs.append(cur)
                cur = [b]
        runs.append(cur)
        for run in runs:
            i0, i1 = m[run[0]], m[run[-1]]
            seg = np.arange(i0, i1 + 1)
            if len(seg) < 2:
                continue
            acts = act[seg]
            nA = HOLDS_A[acts].sum()
            nL = HOLDS_L[acts].sum()
            nRA = (acts == 2).sum()
            rel_r = [(st[i], SHORT[act[i]]) for i in seg if rnd[i] and not HOLDS_A[act[i]]]
            rel_p = [(st[i], SHORT[act[i]]) for i in seg if (not rnd[i]) and not HOLDS_A[act[i]]]
            js = [st[i] for i in seg if z["jump_start"][i]]
            # next rows after the visit: where did Mario go
            nxt = i1 + 1
            after = ""
            if nxt < n and ep[nxt] == e:
                k2 = np.arange(nxt, min(nxt + 12, m[-1] + 1))
                after = f"next12 x {xb[k2].min()}..{xb[k2].max()} minrow {z['mario_row_bottom'][k2].min()}"
            else:
                after = f"EPISODE END ({r['end']})"
            aheld_in = z["a_run"][i0]
            g_try = []
            for i in seg:
                k = pos.get(i)
                if k is not None:
                    g_try.append(int(c["Q_try1"][k].argmax() if call == 1 else c["Q_base"][k].argmax()))
            gl = np.bincount(np.array(g_try, int), minlength=12) if g_try else np.zeros(12, int)
            gtxt = ",".join(f"{SHORT[a]}:{gl[a]}" for a in np.argsort(-gl)[:4] if gl[a])
            lines.append(f"  {name} base steps {st[i0]}-{st[i1]} ({len(seg)} dec), arrive a_run {aheld_in}, x {xb[seg].min()}-{xb[seg].max()};"
                         f" greedy {gtxt}; taken A {nA} L {nL} RA {nRA}; random releases {rel_r}; policy releases {rel_p[:6]}{'...' if len(rel_p) > 6 else ''};"
                         f" jump starts {js}; then {after}")
    if lines:
        print(f"ep {e:2d} [{r['end']} max {r['max_x']} len {r['length']}]")
        print("\n".join(lines))
