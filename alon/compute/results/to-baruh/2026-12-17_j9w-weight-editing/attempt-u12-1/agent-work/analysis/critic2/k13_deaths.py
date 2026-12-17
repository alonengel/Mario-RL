"""Call-4 deaths: for every game, the step-3 edits that decided any of the last N decisions (default 20), and the last
decided row before the death (any distance), with its x and the number of decisions before the end.
Decided = removing the edit alone from try3 changes the greedy action (non-random rows).
Usage: python work/analysis/critic2/k13_deaths.py [N]"""
import sys

import numpy as np

from k00_lib import load, nets, SH, state_str, ZNAMES

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
W3 = nets(["try3"])["try3"]["9.weight"].astype(np.float64)
d = load(4)
h = np.maximum(d["pre3"].astype(np.float64), 0)
q3 = d["Q_try3"].astype(np.float64)
g3 = q3.argmax(1)
terms = {"E122": np.zeros_like(q3), "E10": np.zeros_like(q3), "E4": h[:, [4]] * W3[:, 4][None, :]}
terms["E122"][:, 5] = 0.6 * h[:, 122]
terms["E10"][:, 3] = 8.0 * h[:, 10]
dec = {k: ((q3 - t).argmax(1) != g3) & ~d["random"] for k, t in terms.items()}
anyd = dec["E122"] | dec["E10"] | dec["E4"]
for ep in range(30):
    m = np.flatnonzero(d["episode"] == ep)
    L = d["res"]["episodes"][ep]["length"]
    mx = d["res"]["episodes"][ep]["max_x"]
    last = m[d["step"][m] >= L - N]
    inlast = [(k, i) for i in last for k in dec if dec[k][i]]
    allk = m[anyd[m]]
    lastany = allk[-1] if len(allk) else None
    rnd = m[d["random"][m] & (d["step"][m] >= L - N)]
    txt = ", ".join(f"{k} s{d['step'][i]} x{d['x_before'][i]} {SH[(q3[i] - terms[k][i]).argmax()]}->{SH[g3[i]]}"
                    for k, i in inlast)
    la = (f"s{d['step'][lastany]} x{d['x_before'][lastany]} ({L - d['step'][lastany]} before the end)"
          if lastany is not None else "none")
    print(f"e{ep:2d} max x {mx:4d} ({ZNAMES[d['zone'][m[-1]]]}): step-3 decisions in the last {N}: "
          f"{txt if txt else 'none'} | last step-3 decision anywhere: {la} | random actions in the last {N}: "
          f"{', '.join(f's{d[chr(115)+chr(116)+chr(101)+chr(112)][i]} {SH[d[chr(97)+chr(99)+chr(116)+chr(105)+chr(111)+chr(110)][i]]}' for i in rnd) or 'none'}")
