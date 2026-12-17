"""Enemy erasure test in the late level: for given decisions, paint every non-Mario object that sits on static sky
(late sky map, l05) with the sky value 137 in all 4 frames of the observation (component dilated by 1 px), then
recompute Q exactly with the step-1 network. Prints recorded vs erased: top action, a_pref, qmax, RA-RB, RAB-RB.
Writes img/erase_NAME.png (original | erased, newest frame) for a visual check.
Usage: python work/analysis/late/l12_erase.py NAME CALL EP STEP [STEP ...] [-- CALL EP STEP ...]"""
import sys
import numpy as np
from latelib import load, load_weights, qh, obs_for, stack_index, write_png, montage, short, ROOT, HERE, A_ACT, NONA_ACT
from l12_erase_lib import erase_frame, box

w1 = load_weights(ROOT / "work" / sys.argv.pop(sys.argv.index("--net") + 1)) if "--net" in sys.argv else \
    load_weights(ROOT / "work" / "try1.npz")
if "--net" in sys.argv:
    sys.argv.remove("--net")


args = sys.argv[2:]
name = sys.argv[1]
groups, cur = [], []
for a in args:
    if a == "--":
        groups.append(cur)
        cur = []
    else:
        cur.append(int(a))
groups.append(cur)
tiles = []
print("call ep step   x   ft act | recorded: top aP qmax RA-RB RAB-RB | erased: top aP qmax RA-RB RAB-RB | px erased")
for g in groups:
    call, e, steps = g[0], g[1], g[2:]
    res, tr, z = load(call)
    si = stack_index(tr)
    for s in steps:
        i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
        obs = obs_for(tr, np.array([i]))
        er = obs.copy()
        npx = 0
        for j in range(4):
            r = si[i, j]
            er[0, j], n = erase_frame(obs[0, j], int(z["camera_x"][r]), box(z, r))
            npx += n
        q, _ = qh(w1, np.concatenate([obs, er]))

        def desc(qq):
            ap = qq[A_ACT].max() - qq[NONA_ACT].max()
            return f"{short(qq.argmax()):4s} {ap:+6.2f} {qq.max():6.1f} {qq[2]-qq[3]:+6.2f} {qq[4]-qq[3]:+6.2f}"
        print(f"c{call} e{e:2d} s{s:4d} {tr['x_before'][i]:5d} {z['mario_row_bottom'][i]:3d} {short(tr['action'][i]):4s} | "
              f"{desc(q[0])} | {desc(q[1])} | {npx}")
        tiles += [obs[0, 3, 12:], er[0, 3, 12:]]
write_png(HERE / "img" / f"erase_{name}.png", montage(tiles, cols=4, scale=3))
