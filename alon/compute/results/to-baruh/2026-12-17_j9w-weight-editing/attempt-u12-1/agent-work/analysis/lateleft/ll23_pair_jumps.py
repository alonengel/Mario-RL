"""Goomba pair after pit 2 (Goombas walk left at x ~1530-1560 while Mario is at 1450-1520): for every game of calls
0-3 that got beyond x 1440, list the decisions from x 1440 to the end of the pair zone (1560): action (* random),
step-2 greedy, ground/air, A held before, and whether the decision started a jump (A pressed on the ground after a
non-A decision). Outcome: passed (max x >= 1560) or death x.
Usage: python work/analysis/lateleft/ll23_pair_jumps.py"""
import numpy as np
from lllib import load, NAMES, HOLDS_A

for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, res = d["tr"], d["z"], d["res"]
    print(f"\n=== call {call}")
    for e in range(30):
        mx = res["episodes"][e]["max_x"]
        if mx < 1440:
            continue
        r = np.flatnonzero(tr["episode"] == e)
        r = r[(tr["x_before"][r] >= 1440) & (tr["x_before"][r] < 1560)]
        seq = []
        for i in r:
            a = int(tr["action"][i])
            prev = int(tr["action"][i - 1]) if i > 0 and tr["episode"][i - 1] == e else -1
            feet = int(z["mario_row_bottom"][i])
            ground = 70 <= feet <= 74
            start = ground and HOLDS_A[a] and prev >= 0 and not HOLDS_A[prev]
            p = d["pos"][i]
            g2 = NAMES[int(np.argmax(d["q2"][p]))] if p >= 0 else "?"
            seq.append(f"x{int(tr['x_before'][i])}{'G' if ground else 'a'}:{NAMES[a]}{'*' if tr['random'][i] else ''}"
                       f"{'(s2 ' + g2 + ')' if g2 != NAMES[a] else ''}{'^JUMP' if start else ''}")
        out = "PASSED" if mx >= 1560 else f"died {mx}"
        print(f"  e{e:2d} {out:10s} " + " ".join(seq))
