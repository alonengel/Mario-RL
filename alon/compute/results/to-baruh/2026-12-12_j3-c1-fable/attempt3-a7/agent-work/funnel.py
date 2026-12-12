import sys, json
import numpy as np
for call in [int(c) for c in sys.argv[1:]]:
    res = json.load(open(f"log/calls/{call:03d}/result.json"))
    mx = np.array([r["max_x"] for r in res["episodes"]])
    def cnt(lo, hi): return int(((mx >= lo) & (mx < hi)).sum())
    stages = [("goomba1 <320", 0, 320), ("pipes 320-940", 320, 940), ("pit1 940-1160", 940, 1160), ("bricks 1160-1380", 1160, 1380), ("pit2 1380-1440", 1380, 1440),
              ("block 1440-1560", 1440, 1560), ("koopa 1560-1700", 1560, 1700), ("1700-1900", 1700, 1900), ("4 goombas 1900-2100", 1900, 2100), ("stairs 2100-3000", 2100, 3000), ("end >=3000", 3000, 9999)]
    alive = 30; out = []
    for name, lo, hi in stages:
        d = cnt(lo, hi); out.append(f"{name}: {d}/{alive}"); alive -= d
    print(f"call {call} ({res['kind']}, score {res['score']}): " + " | ".join(out))
