"""Left braking on top of / over pipe 4 (x 898-965) versus the pipe-4 landing and the pit-1 outcome, calls 0-4.

For every approach (approaches.json): number of Left decisions (greedy / random) with x in [898, 965] before the
landing, landing x and dx, whether a hop (take-off at d > 101) followed, outcome. Then a pooled table by the number of
greedy Left decisions and by the landing x. Games identical across calls 1/2 (same trajectory up to pit 1) are marked.
Also lists pre230 at every greedy-Left row at x 898-965 (step-3 unit 4 = relu(pre230 - 31) vetoes Left).
Usage: python p15_braking.py -> braking.txt
"""
import json

import numpy as np

from p1lib import HERE, load, cache, HOLDS_L, SHORT

recs = json.loads((HERE / "approaches.json").read_text())
lines, rows = [], []
cur = None
pre230 = []
for rec in recs:
    call, e = rec["call"], rec["ep"]
    if call != cur:
        res, tr, z = load(call)
        c = cache(call)
        pos = {r: i for i, r in enumerate(c["rows"])}
        cur = call
    m = np.flatnonzero(tr["episode"] == e)
    L0 = m[np.flatnonzero((tr["x_before"][m] == rec["L0_x"]))[0]]
    pre = m[m < L0]
    # Left on top of / over pipe 4 only (feet above ground level); walk-backs at the pipe-4 base are not braking
    sel = [i for i in pre if 898 <= tr["x_before"][i] <= 965 and HOLDS_L[tr["action"][i]]
           and 0 <= z["mario_row_bottom"][i] <= 66]
    ng = sum(1 for i in sel if not tr["random"][i])
    nr = len(sel) - ng
    for i in sel:
        if not tr["random"][i] and i in pos:
            pre230.append((call, e, int(tr["x_before"][i]), SHORT[tr["action"][i]], int(z["mario_row_bottom"][i]),
                           float(c["pre"][pos[i], 230])))
    hop = any(t["d"] > 101 for t in rec["takeoffs"])
    hop_net = any(t["d"] > 101 and not t["random"] for t in rec["takeoffs"])
    rows.append((call, e, ng, nr, rec["L0_x"], rec["L0_dx"], hop, hop_net, rec["outcome"]))
    lines.append(f"c{call} e{e:2d}: greedy Left on/over pipe 4 {ng} (random {nr}) | landing {rec['L0_x']} dx {rec['L0_dx']} "
                 f"A-held {rec['L0_Aheld']} | hop {'yes' if hop else 'no '} (network {'yes' if hop_net else 'no '}) | "
                 f"{rec['outcome']}")
dup = {(2, e) for e in (1, 6, 9, 13, 17, 24)}  # call-2 games identical to call 1 up to pit 1
lines.append("\nPooled, unique trajectories (call-2 games 1, 6, 9, 13, 17, 24 = call-1 games, counted once):")
u = [r for r in rows if (r[0], r[1]) not in dup]
for lo, hi, lab in ((0, 0, "0 greedy lefts"), (1, 1, "1"), (2, 2, "2"), (3, 9, "3+")):
    s = [r for r in u if lo <= r[2] <= hi]
    if s:
        lines.append(f"  {lab:15s}: {len(s):2d} approaches, landing x median {np.median([r[4] for r in s]):.0f}, "
                     f"network hops {sum(r[7] for r in s)}, pit-1 deaths {sum(r[8] == 'DIED_PIT1' for r in s)}")
for lo, hi in ((940, 969), (970, 984), (985, 999), (1000, 1100)):
    s = [r for r in u if lo <= r[4] <= hi]
    if s:
        lines.append(f"  landing x {lo}-{hi}: {len(s):2d} approaches, network hops {sum(r[7] for r in s)}, "
                     f"pit-1 deaths {sum(r[8] == 'DIED_PIT1' for r in s)} (of which hop/F2 "
                     f"{sum(r[8] == 'DIED_PIT1' and r[6] for r in s)})")
lines.append("\npre230 at greedy-Left rows x 898-965 (unit 4 fires above 31):")
for p in pre230:
    lines.append(f"  c{p[0]} e{p[1]:2d} x {p[2]} {p[3]:4s} feet {p[4]:3d} pre230 {p[5]:6.2f}")
v = np.array([p[5] for p in pre230])
lines.append(f"  n {len(v)}, above 31: {(v > 31).sum()}, quartiles {np.quantile(v, [0.25, 0.5, 0.75]).round(2)}")
(HERE / "braking.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
