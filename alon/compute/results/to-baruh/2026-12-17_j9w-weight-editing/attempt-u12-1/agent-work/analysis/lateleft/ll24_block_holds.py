"""Block group (x 1140-1290), calls 0-3: for each game that passed pit 1, the first jump start after x 1140, its hold
(decisions with A from the take-off), the actions in the first 4 decisions, any left action in the zone, and the
outcome (passed 1290 or death x). Checks the late report's rule (hold >= 3 -> rises to the block top -> Goomba).
Usage: python work/analysis/lateleft/ll24_block_holds.py"""
import numpy as np
from lllib import load, NAMES, HOLDS_A, LEFT

for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, res = d["tr"], d["z"], d["res"]
    print(f"\n=== call {call}")
    for e in range(30):
        mx = res["episodes"][e]["max_x"]
        if mx < 1140:
            continue
        r = np.flatnonzero(tr["episode"] == e)
        r = r[(tr["x_before"][r] >= 1136) & (tr["x_before"][r] < 1290)]
        js = [k for k in range(1, len(r)) if HOLDS_A[int(tr["action"][r[k]])] and not HOLDS_A[int(tr["action"][r[k - 1]])]
              and 70 <= int(z["mario_row_bottom"][r[k]]) <= 74]
        lefts = [f"x{int(tr['x_before'][i])}:{NAMES[int(tr['action'][i])]}{'*' if tr['random'][i] else ''}"
                 for i in r if int(tr["action"][i]) in LEFT]
        if js:
            k = js[0]
            hold = 0
            while k + hold < len(r) and HOLDS_A[int(tr["action"][r[k + hold]])]:
                hold += 1
            acts = " ".join(f"{NAMES[int(tr['action'][r[j]])]}{'*' if tr['random'][r[j]] else ''}"
                            for j in range(k, min(k + 4, len(r))))
            tj = f"take-off x {int(tr['x_before'][r[k]])} hold {hold} [{acts}]"
        else:
            tj = "no ground take-off found"
        out = "passed" if mx >= 1290 else f"DIED {mx}"
        print(f"  e{e:2d} {out:9s} {tj:55s} lefts: {' '.join(lefts)}")
