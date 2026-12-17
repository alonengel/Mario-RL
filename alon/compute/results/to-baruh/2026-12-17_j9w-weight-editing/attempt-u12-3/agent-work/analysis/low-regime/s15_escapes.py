"""How did the base network get past a pipe after being stopped at its base?
For every arrival at a pipe base (x within 3 px of 594 / 722 / 898), find the A-press (non-A -> A action) that started the
jump which finally passed the pipe (x > block + 16 afterwards without returning to the base), and classify the release
(the non-A decision before the press) and the press as policy or random. Also: the edited argmax at those two rows.
"""
import numpy as np

from lr_common import HAS_A, HERE, NAMES, basic

d = basic()
ep, pos, x, act, rnd, qmax = d["ep"], d["pos"], d["x"], d["act"], d["rnd"], d["qmax"]
z = np.load(HERE / "edit_rows.npz")
rows = z["rows"]
newmap = {}
for k in ("E1a", "E1b", "E1c"):
    a1 = np.load(HERE / f"edit_{k}_argmax.npy")
    m = np.full(d["n"], -1)
    m[rows] = a1
    newmap[k] = m
qarg = d["q"].argmax(1)
print("ep pipe | first-at-base pos | press pos (x) by | release pos by | decisions at base before press | Qmax at press+3 | edited argmax at release / press (E1a, E1b, E1c)")
tot = {"pol/pol": 0, "rnd/pol": 0, "pol/rnd": 0, "rnd/rnd": 0}
for e in range(30):
    er = np.flatnonzero(ep == e)
    for blk in (594, 722, 898):
        at = er[np.abs(x[er] - blk) <= 3]
        if len(at) == 0:
            continue
        passed = er[x[er] > blk + 16]
        if len(passed) == 0:
            print(f"{e:2d} {blk} | at base from pos {pos[at[0]]} | never passed ({d['epend'][at[0]]}, {len(at)} rows at base)")
            continue
        p_pass = passed[0]
        # last time at the base before passing
        before = at[at < p_pass]
        if len(before) == 0:
            continue
        # find the A press: last row r <= p_pass with HAS_A[act[r]] and not HAS_A[act[r-1]] (same episode)
        press = None
        for r in range(p_pass, er[0], -1):
            if HAS_A[act[r]] and not HAS_A[act[r - 1]] and blk - 40 <= x[r] <= blk + 3:
                press = r
                break
        if press is None:
            print(f"{e:2d} {blk} | no press found")
            continue
        rel = press - 1
        kind = f"{'rnd' if rnd[rel] else 'pol'}/{'rnd' if rnd[press] else 'pol'}"
        n_at = int(np.sum((before <= press)))
        stalled = n_at >= 2
        if stalled:
            tot[kind] += 1
        ed = " ".join(f"{k}:{NAMES[newmap[k][rel]] if newmap[k][rel] >= 0 else '?'}/{NAMES[newmap[k][press]] if newmap[k][press] >= 0 else '?'}" for k in newmap)
        print(f"{e:2d} {blk} | {pos[before[0]]:4d} | press {pos[press]:4d} (x {x[press]}) {NAMES[act[press]]}{'*' if rnd[press] else ''} "
              f"| release {pos[rel]:4d} {NAMES[act[rel]]}{'*' if rnd[rel] else ''} (argmax {NAMES[qarg[rel]]}) | {n_at:3d} | "
              f"{qmax[min(press + 3, er[-1])]:5.1f} | {ed}{'' if stalled else '  (no stall: jumped on arrival)'}")
print("\nstalled-at-base escapes by (release / press) source:", tot)
