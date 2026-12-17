"""First divergence between two calls per game (same start, same random schedule): the first step where the recorded
action or x differs. Usage: python work/analysis/gap23b/gb16_diverge.py CALL_A CALL_B"""
import sys
import numpy as np
from gblib import load, SHORT

a, b = int(sys.argv[1]), int(sys.argv[2])
ra, ta, _ = load(a)
rb, tb, _ = load(b)
out = []
for e in range(30):
    ma = np.flatnonzero(ta["episode"] == e)
    mb = np.flatnonzero(tb["episode"] == e)
    n = min(len(ma), len(mb))
    d = None
    for k in range(n):
        i, j = ma[k], mb[k]
        if ta["step"][i] != tb["step"][j] or ta["x_before"][i] != tb["x_before"][j] or ta["action"][i] != tb["action"][j]:
            d = (ta["step"][i], ta["x_before"][i], SHORT[ta["action"][i]], SHORT[tb["action"][j]])
            break
    if d is None and len(ma) == len(mb):
        out.append(f"e{e}: identical (max x {ra['episodes'][e]['max_x']})")
    elif d is None:
        out.append(f"e{e}: same up to the shorter end (lengths {len(ma)} / {len(mb)})")
    else:
        out.append(f"e{e}: first difference at s{d[0]} x{d[1]}: {d[2]} -> {d[3]} (max x {ra['episodes'][e]['max_x']} -> {rb['episodes'][e]['max_x']})")
print("\n".join(out))
