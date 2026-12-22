"""Where (x, feet cell) would a rule reference choose special actions on recorded maps?  Intent check.
    python work/where.py REF CALL [CALL ...]"""
import importlib, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "work")
ref = importlib.import_module(sys.argv[1])
for call in sys.argv[2:]:
    t = np.load(f"log/calls/{int(call):03d}/trace.npz")
    pic, ep, x = t["picture"], t["episode"], t["x_before"]
    cnt = Counter()
    for i in range(3, len(pic)):
        if ep[i - 3] != ep[i]:
            continue
        a, why = ref.decide(pic[i - 3:i + 1])
        if a not in (3, 4):
            f = ref.feet(pic[i])
            cnt[(why, int(x[i]) // 16, f)] += 1
    print("call", call)
    for (why, col, f), k in sorted(cnt.items(), key=lambda z: (z[0][0], z[0][1])):
        print(f"   {why:11s} level col {col:4d} feet {f}  x{k}")
