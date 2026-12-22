"""Last K decisions of every episode that died: python work/deaths.py CALL [K] [ep ep ...]"""
import sys

import numpy as np

from lib import ACT, CH, load

call = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
only = [int(v) for v in sys.argv[3:]]
res, t = load(call)
for r in res["episodes"]:
    e = r["episode"]
    if only and e not in only:
        continue
    if not only and r["end"] != "died":
        continue
    m = np.flatnonzero(t["episode"] == e)
    sel = m[-K:]
    print(f"=== ep {e} {r['end']} max_x {r['max_x']} len {r['length']}")
    print(" ".join(f"x{t['x_before'][j]:<15d}" for j in sel))
    for row in range(3, 13):
        print(" ".join("".join(CH[t["picture"][j][row]]) for j in sel))
    print(" ".join(f"{(ACT[t['action'][j]] + ('*' if t['random'][j] else '')):<16s}" for j in sel))
    print(" ".join(f"{('2nd ' + ACT[np.argsort(-t['q'][j])[1]] if not t['random'][j] else 'pol ' + ACT[np.argmax(t['q'][j])]):<16s}" for j in sel))
    print(" ".join(f"{'qmax %.1f' % t['q'][j].max():<16s}" for j in sel))
    print()
