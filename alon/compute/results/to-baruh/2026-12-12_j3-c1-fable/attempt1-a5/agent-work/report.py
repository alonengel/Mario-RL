"""Compact comparison of calls: deaths by zone, stalls, first-goomba jump.  python work/report.py CALL [CALL ...]"""
import json, sys
import numpy as np

ZONES = [(0, 320, "goomba 1"), (320, 560, "pipe 1 area"), (560, 720, "after pipe 2"), (720, 900, "pipes 3-4"),
         (900, 1160, "pit 1"), (1160, 1300, "1160-1300"), (1300, 1440, "pit 2"), (1440, 1560, "brick 1505"),
         (1560, 1700, "koopa"), (1700, 1860, "1700-1860"), (1860, 1980, "pair A"), (1980, 2100, "pair B"),
         (2100, 2330, "stairs 1"), (2330, 2560, "stairs 2 / pit 3"), (2560, 3100, "end part"), (3100, 9999, "flag")]
for call in sys.argv[1:]:
    res = json.load(open(f"log/calls/{call}/result.json"))
    t = np.load(f"log/calls/{call}/trace.npz")
    ep, xb, act = t["episode"], t["x_before"], t["action"]
    mx = [r["max_x"] for r in res["episodes"]]
    print(f"=== call {call}: score {res['score']} median {res['median']} flags {res['finished_level']}  time_limit {sum(r['end'] == 'time_limit' for r in res['episodes'])}")
    print("   ends: " + "  ".join(f"{name}:{sum(a <= x < b for x in mx)}" for a, b, name in ZONES if sum(a <= x < b for x in mx)))
    # stalls: decisions spent with unchanged x, per obstacle
    stall = {}
    for e in np.unique(ep):
        x = xb[ep == e]
        same = np.r_[False, x[1:] == x[:-1]]
        for xv in np.unique(x[same]):
            n = int((x == xv).sum())
            if n >= 10:
                stall.setdefault(int(xv), []).append(n)
    print("   stalls (x: number of games, mean decisions): " + "  ".join(f"{x}: {len(v)} x {np.mean(v):.0f}" for x, v in sorted(stall.items()) if len(v) >= 1))
    # first goomba jump: number of consecutive 1s starting at the first 1 with x >= 240
    holds = []
    for e in np.unique(ep):
        m = (ep == e)
        x = xb[m]; a = act[m]
        i = np.flatnonzero((x >= 240) & (a == 1))
        if len(i) == 0:
            continue
        j = i[0]; n = 0
        while j + n < len(a) and a[j + n] == 1:
            n += 1
        holds.append(n)
    print("   first-goomba jump, number of held decisions:", dict(zip(*np.unique(holds, return_counts=True))))
