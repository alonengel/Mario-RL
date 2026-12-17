"""List the MID+HIGH changed rows of one candidate (call 001) with phase, A consequence and heuristic tag.
usage: python -B s6_rows.py NAME [call]"""
import sys

import numpy as np
from syn2 import HERE, SHORT, load, apply, a_cons
from s3_eval import E
from s5_summary import GOOD, BAD, PHN  # noqa: F401  (s5 prints its table on import; harmless)

nm = sys.argv[1]
call = int(sys.argv[2]) if len(sys.argv) > 2 else 1
W9, b9 = apply(E[nm])
d = load(call)
qn = d["h"] @ W9.T + b9
an = qn.argmax(1)
ch = (an != d["a_ref"]) & (d["reg"] != "LOW")
lines = [f"\n#### {nm}, call {call:03d}: MID+HIGH changed rows (tag: + good, - bad, . unclear by the A-trap heuristic)"]
for j in np.flatnonzero(ch):
    ph = PHN[d["ph"][j]]
    c = a_cons(d["prevA"][j], d["a_ref"][j], an[j])
    tag = "+" if (ph, c) in GOOD else ("-" if (ph, c) in BAD else ".")
    gap = d["q_ref"][j, d["a_ref"][j]] - d["q_ref"][j, an[j]]
    lines.append(f" {tag} ep {d['ep'][j]:2d} pos {d['pos'][j]:3d} x {d['x'][j]:4d} {d['zone'][j]:9s} {d['reg'][j]:4s} "
                 f"ph {ph} {SHORT[d['a_ref'][j]]:>3s}->{SHORT[an[j]]:<3s} gap {gap:5.2f} [{c}]{' rnd' if d['rnd'][j] else ''}")
txt = "\n".join(lines)
print(txt)
with open(HERE / "s6_rows.txt", "a", encoding="utf-8") as f:
    f.write(txt + "\n")
