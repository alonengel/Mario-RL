"""Verify headline numbers used in the synthesis."""
import numpy as np
from syn_common import load, NAMES, HAS_A, regime_of

d = load()
t, rows, q, h = d["t"], d["rows"], d["q"], d["h"]
qrec = d["qrec"]
print("rows rebuilt", len(rows), "max|dQ| exact vs recorded", np.abs(q - qrec[rows]).max(),
      "argmax agree", (q.argmax(1) == qrec[rows].argmax(1)).mean())
qmax = qrec.max(1)
reg = regime_of(qmax)
for r in ("LOW", "MID", "HIGH"):
    print(r, (reg == r).sum())
# note: atlas analysts used HIGH > 50 and LOW <= 5, MID the rest
to = [3, 4, 15, 24, 28]
low = qmax <= 5
print("LOW rows from timeout games", np.isin(d["ep"], to)[low].sum(), "of", low.sum())
# value readout
W9, b9 = d["w"]["9.weight"].astype(np.float64), d["w"]["9.bias"].astype(np.float64)
m = W9.mean(0)
v = h @ m
for r in ("LOW", "MID", "HIGH"):
    s = reg[rows] == r
    print(r, "v median %.2f p5 %.2f p95 %.2f" % tuple(np.percentile(v[s], [50, 5, 95])))
print("9.bias centred", np.round(b9 - b9.mean(), 3))
# episodes summary
for e in d["res"]["episodes"]:
    print(e["episode"], e["start_steps"], e["length"], e["max_x"], e["end"])
# action histogram of policy decisions by regime
pol = ~d["rnd"]
for r in ("LOW", "MID", "HIGH"):
    s = (reg == r) & pol
    c = np.bincount(d["act"][s], minlength=12)
    print(r, {NAMES[a]: int(c[a]) for a in range(12) if c[a]}, "A-held share %.2f" % HAS_A[d["act"][s]].mean())
# random actions count
print("random rows", d["rnd"].sum(), "share", d["rnd"].mean())
