import numpy as np, sys
sys.path.insert(0, "work")
from common import *
c0, c1, e = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0, _ = load_trace(c0); t1, _ = load_trace(c1)
i0 = np.flatnonzero(t0["episode"] == e); i1 = np.flatnonzero(t1["episode"] == e)
n = min(len(i0), len(i1))
for k in range(n):
    a, b = i0[k], i1[k]
    if t0["action"][a] != t1["action"][b] or t0["x_before"][a] != t1["x_before"][b]:
        print(f"ep {e}: first difference at row {k} step {t0['step'][a]}: base x={t0['x_before'][a]} a={NAMES[t0['action'][a]]} | new x={t1['x_before'][b]} a={NAMES[t1['action'][b]]}{'*' if t1['random'][b] else ''}")
        lo = max(0, k - 3)
        print("  base:", " ".join(f"{t0['x_before'][i]}:{NAMES[t0['action'][i]]}{'*' if t0['random'][i] else ''}({t0['q'][i].max():.0f})" for i in i0[lo:k + 12]))
        print("  new :", " ".join(f"{t1['x_before'][i]}:{NAMES[t1['action'][i]]}{'*' if t1['random'][i] else ''}({t1['q'][i].max():.0f})" for i in i1[lo:k + 12]))
        break
else:
    print(f"ep {e}: identical for {n} rows")
