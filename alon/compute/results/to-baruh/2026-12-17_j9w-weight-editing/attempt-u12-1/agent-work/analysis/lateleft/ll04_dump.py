"""Per-decision dump of games: step, x, dx, feet row, ground state, action taken (* = random), greedy of the
recorded network, a_pref, left lead (recorded), greedy and left lead of the step-2 network on the same observation,
and optional unit pre-activations (step-2 cache).
Usage: python work/analysis/lateleft/ll04_dump.py CALL EP[,EP...] [XLO XHI] [--units=u1,u2,...]"""
import sys
import numpy as np
from lllib import load, NAMES, left_lead

args = [a for a in sys.argv[1:] if not a.startswith("--")]
units = []
for a in sys.argv[1:]:
    if a.startswith("--units="):
        units = [int(u) for u in a.split("=")[1].split(",")]
call, eps = int(args[0]), [int(e) for e in args[1].split(",")]
xlo = float(args[2]) if len(args) > 2 else -1
xhi = float(args[3]) if len(args) > 3 else 1e9
d = load(call)
tr, z = d["tr"], d["z"]
for ep in eps:
    r = np.flatnonzero(tr["episode"] == ep)
    r = r[(tr["x_before"][r] >= xlo) & (tr["x_before"][r] <= xhi)]
    print(f"\ncall {call} ep {ep}: max x {d['res']['episodes'][ep]['max_x']} end {d['res']['episodes'][ep]['end']}")
    hdr = (f"{'step':>4s} {'x':>5s} {'dx':>4s} {'feet':>4s} g {'action':>7s} {'greedy':>6s} {'apref':>6s} {'Llead':>6s} "
           f"{'qmax':>6s} | s2:{'greedy':>6s} {'Llead':>6s}")
    if units:
        hdr += " | " + " ".join(f"{u:>6d}" for u in units)
    print(hdr)
    for i in r:
        q = tr["q"][i]
        g = int(np.argmax(q))
        apref = q[[2, 4, 5, 7, 9]].max() - q[[0, 1, 3, 6, 8, 10, 11]].max()
        dx = z["dx"][i]
        feet = z["mario_row_bottom"][i]
        gs = "G" if z["on_ground"][i] else ("A" if z["airborne"][i] else "?")
        a = int(tr["action"][i])
        p = d["pos"][i]
        s2 = ""
        if p >= 0:
            q2 = d["q2"][p]
            s2 = f"{NAMES[int(np.argmax(q2))]:>6s} {left_lead(q2):6.2f}"
            if units:
                s2 += " | " + " ".join(f"{d['pre'][p, u]:6.1f}" for u in units)
        print(f"{int(tr['step'][i]):4d} {int(tr['x_before'][i]):5d} {dx:4.0f} {feet:4d} {gs} "
              f"{NAMES[a] + ('*' if tr['random'][i] else ''):>7s} "
              f"{NAMES[g]:>6s} {apref:6.2f} {left_lead(q):6.2f} {q.max():6.1f} | {s2}")
