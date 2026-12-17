"""Context for changed rows: compact sequence + unit 139 value. python s5_ctx.py EP FROM TO"""
import sys
from fg import *  # noqa

e, a0, a1 = map(int, sys.argv[1:4])
t, res, w = load_all()
r = ep_rows(t, e)
H = t["hidden"]
out = []
for p in range(a0, min(a1, len(r))):
    i = r[p]
    edge = "^" if HAS_A[t["action"][i]] and p > 0 and not HAS_A[t["action"][r[p - 1]]] else ""
    out.append(f"{p}:{t['x_before'][i]}:{SHORT[t['action'][i]]}{'*' if t['random'][i] else ''}{edge}:"
               f"Q{t['q'][i].max():.0f}:h139={float(H[i, 139]):.1f}")
for k in range(0, len(out), 6):
    print("  ".join(out[k:k + 6]))
