"""Last decisions before every death in the pipe zone, with Mario's top row and Goomba offsets (goomba_x - mario_x).
python work/analysis/pipe-zone/deaths.py [N]"""
import sys

import numpy as np

from pz import HAS_A, HERE, SHORT, load_trace

N = int(sys.argv[1]) if len(sys.argv) > 1 else 14
t, res = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
gb = np.load(HERE / "goombas.npz")
for info in res["episodes"]:
    e = info["episode"]
    if info["end"] != "died" or not (560 <= info["max_x"] <= 920):
        continue
    rows = np.flatnonzero(t["episode"] == e)
    print(f"=== ep {e} died, max_x {info['max_x']}, decisions {len(rows)}")
    for p in range(max(0, len(rows) - N), len(rows)):
        i = rows[p]
        a = int(t["action"][i])
        fresh = HAS_A[a] and not HAS_A[int(t["action"][rows[p - 1]])]
        o = gb["off"][i][np.isfinite(gb["off"][i])]
        o = sorted(o, key=abs)
        top = mp["top"][i]
        print(f"  pos {p:4d} x {t['x_before'][i]:4d} {SHORT[a]:4s}{'*' if t['random'][i] else ' '}{'^' if fresh else ' '} "
              f"Qmax {t['q'][i].max():6.1f} top {'?' if not np.isfinite(top) else int(top):>2} goombas {[int(round(v)) for v in o]}")
