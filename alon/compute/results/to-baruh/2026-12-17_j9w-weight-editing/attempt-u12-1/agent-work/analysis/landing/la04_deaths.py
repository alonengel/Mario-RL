"""Per-death dump for a call: the last N decisions of every game that died (or of selected games), with the state-table
vertical state, A held before, the recorded action (* = random), try3's a_pref and greedy, the touchdown/jump-start
marks, and for touchdown rows the event class of la02.
Usage: python work/analysis/landing/la04_deaths.py CALL [N] [EP ...]"""
import sys

import numpy as np

from lalib import HERE, load, SH, HA

call = int(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
eps_sel = [int(a) for a in sys.argv[3:]]
d = load(call)
z = d["z_all"]
tr = d["tr"]
E = dict(np.load(HERE / "events.npz", allow_pickle=True))
m = E["call"] == call
evmap = {int(r): c for r, c in zip(E["trace_row"][m], E["cls"][m])}
vk = np.full(len(tr["episode"]), -1)
vk[d["rows"]] = np.arange(len(d["rows"]))
Q3 = d["Q3"].astype(np.float64)
ap3 = Q3[:, HA].max(1) - Q3[:, ~HA].max(1)
lines = []
for r in d["res"]["episodes"]:
    e = r["episode"]
    if eps_sel and e not in eps_sel:
        continue
    if not eps_sel and r["end"] != "died":
        continue
    rows = np.flatnonzero(tr["episode"] == e)
    lines.append(f"\n=== call {call} ep {e}: max x {r['max_x']}, {r['end']}, length {r['length']}")
    for i in rows[-N:]:
        k = vk[i]
        v = "G" if z["on_ground"][i] else ("^" if z["ascending"][i] else ("v" if z["descending"][i] else "-"))
        if not z["found"][i]:
            v = "?"
        g = SH[int(Q3[k].argmax())] if k >= 0 else "?"
        a = f"{ap3[k]:6.2f}" if k >= 0 else "   nan"
        mark = ""
        if i in evmap:
            mark += f" TD[{evmap[i]}]"
        if z["jump_start"][i]:
            mark += " JS"
        lines.append(f"  s{tr['step'][i]:4d} x{tr['x_before'][i]:5d} ft{z['mario_row_bottom'][i]:3d} {v} Aprev{z['a_held_prev'][i]:2d} "
                     f"rec {SH[tr['action'][i]]:>3s}{'*' if tr['random'][i] else ' '} try3 {g:>3s} ap3 {a}{mark}")
txt = "\n".join(lines)
print(txt)
tag = "_".join(str(e) for e in eps_sel) if eps_sel else "deaths"
(HERE / f"out_la04_c{call}_{tag}.txt").write_text(txt, encoding="utf-8")
