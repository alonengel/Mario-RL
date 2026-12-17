"""Per-decision dump of one episode with state columns and the effect of E1/C1.
Usage: python p02_dump.py CALL EP [FROM] [TO]
Columns: step x dx | feet row, dy, G=on_ground L=landing, cj=can_jump, JS=jump_start, a_run |
         action taken (* random) | greedy of try1 / base / E1only / C1only | h0 (C1 unit), h367, h153 |
         qmax(try1), a_pref(try1), a_pref(base) | top3 Q of the network that played."""
import sys
import numpy as np
from pzc import load, SHORT, HOLDS_A, HERE, apref, top3

call, e = int(sys.argv[1]), int(sys.argv[2])
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
res, tr, z = load(call)
c = np.load(HERE / f"cache_{call:03d}.npz")
rows = c["rows"]
pos = {r: k for k, r in enumerate(rows)}
o = dict(np.load(HERE / f"objs_{call:03d}.npz"))
print(res["episodes"][e])
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
print(" step    x  dx | row  dy fl  cj JS ar | act   | try1 base E1o C1o |   h0  h367  h153 | qmax  aP1   aP0 | top3(played)")
for i in m:
    k = pos.get(i)
    fl = ("G" if z["on_ground"][i] else ".") + ("L" if z["landing"][i] else ".")
    s = (f"{tr['step'][i]:5d} {tr['x_before'][i]:4d} {z['dx'][i]:3.0f} | {z['mario_row_bottom'][i]:3d} {z['dy'][i]:3.0f} {fl} "
         f"{'cj' if z['can_jump'][i] else '  '} {'JS' if z['jump_start'][i] else '  '} {z['a_run'][i]:2d} | "
         f"{SHORT[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} | ")
    if k is None:
        s += "(no full stack)"
        print(s)
        continue
    g = {n: int(c[f"Q_{n}"][k].argmax()) for n in ("try1", "base", "E1only", "C1only")}
    H = c["H_try1"][k].astype(np.float32)
    Hb = c["H_base"][k].astype(np.float32)
    qp = c["Q_try1"][k] if call == 1 else c["Q_base"][k]
    marks = ""
    if g["try1"] != g["base"]:
        marks = " <E1" if g["E1only"] == g["try1"] and g["C1only"] != g["try1"] else (" <C1" if g["C1only"] == g["try1"] and g["E1only"] != g["try1"] else " <E1+C1")
    s += (f"{SHORT[g['try1']]:3s}  {SHORT[g['base']]:3s}  {SHORT[g['E1only']]:3s} {SHORT[g['C1only']]:3s} | "
          f"{H[0]:5.1f} {H[367]:5.1f} {Hb[153]:5.1f} | {qp.max():5.1f} {apref(c['Q_try1'][k])[0]:+5.2f} {apref(c['Q_base'][k])[0]:+5.2f} | {top3(qp)}{marks}")
    kk = np.flatnonzero(o["row"] == i)
    objs = " ".join(f"[{o['lx'][j]-tr['x_before'][i]:+.0f} r{o['top'][j]}-{o['bottom'][j]} n{o['npx'][j]}]" for j in kk
                    if o["bottom"][j] >= 40 and o["npx"][j] >= 4)
    print(s + ("  OBJ " + objs if objs else ""))
