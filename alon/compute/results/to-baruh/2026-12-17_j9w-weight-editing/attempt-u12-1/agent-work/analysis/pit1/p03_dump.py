"""Per-decision dumps of every game that gets past pipe 4 (x >= 900), from x 880 until x 1180 or the end.

Columns: step, x_before, dx (to next), camera, action (* = random), feet row, dy, flags (G on_ground, a airborne,
L landing, r reliable), a_held_prev (hA), a_run, recorded qmax, recorded a_pref, recorded gap, recorded top-3 Q,
and for calls 0-3 the step-3 greedy action on the same observation (S3=..., with its a_pref), from cache3_CCC.npz.
Usage: python p03_dump.py CALL  -> dumps_CCC.txt
"""
import sys

import numpy as np

from p1lib import HERE, load, SHORT, cache, apref, topk, gap

call = int(sys.argv[1])
res, tr, z = load(call)
c = cache(call)
pos = {r: i for i, r in enumerate(c["rows"])}
out = []
for r in res["episodes"]:
    e = r["episode"]
    m = np.flatnonzero(tr["episode"] == e)
    xb = tr["x_before"][m]
    if xb.max() < 900:
        continue
    out.append(f"\n=== call {call} ep {e} max_x {r['max_x']} end {r['end']} length {r['length']} start {r['start_steps']}")
    out.append(" step    x  dx  cam act   row  dy fl  hA arun   qmax  a_pref   gap | recorded top3              | step-3")
    first = np.flatnonzero(xb >= 880)[0]
    for i in m[first:]:
        if tr["x_before"][i] > 1180:
            break
        q = tr["q"][i]
        fl = ("G" if z["on_ground"][i] else "a") + ("L" if z["landing"][i] else ".") + ("r" if z["mario_reliable"][i] else "?")
        s3 = ""
        if i in pos:
            q3 = c["q"][pos[i]]
            g3 = int(q3.argmax())
            g = int(q.argmax())
            s3 = f"S3={SHORT[g3]}({apref(q3):+.2f})" + (" DIFF" if g3 != g and call != 4 else "")
        out.append(f"{tr['step'][i]:5d} {tr['x_before'][i]:4d} {z['dx'][i]:3.0f} {z['camera_x'][i]:4d} "
                   f"{SHORT[tr['action'][i]]:4s}{'*' if tr['random'][i] else ' '}"
                   f" {z['mario_row_bottom'][i]:3d} {z['dy'][i]:3.0f} {fl} {z['a_held_prev'][i]:2d} {z['a_run'][i]:3d}"
                   f" {q.max():6.2f} {apref(q):7.3f} {gap(q):5.3f} | {topk(q):27s} | {s3}")
(HERE / f"dumps_{call:03d}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"wrote dumps_{call:03d}.txt ({len(out)} lines)")
