"""Compact per-game sequence around pipes 2-3 with estimated height.
Each token: x/action/height(px, from picture). 'A' marks actions holding the A button.
python seq.py [EP,EP..] [--xmin 500] [--n 45]"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
p = argparse.ArgumentParser()
p.add_argument("eps", nargs="?", default="")
p.add_argument("--xmin", type=int, default=500)
p.add_argument("--n", type=int, default=40)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
y = np.load(ROOT / "work" / "agents" / "pipe3" / "marioy.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, act, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
h = y["height"]
eps = [int(s) for s in a.eps.split(",")] if a.eps else [e for e in range(30) if x[ep == e].max() >= 540]
for e in eps:
    m = np.flatnonzero(ep == e)
    st = m[np.argmax(x[m] >= a.xmin)]
    r = res["episodes"][e]
    print(f"--- ep {e} max_x {r['max_x']} {r['end']}")
    toks = []
    for i in m[(m >= st)][: a.n]:
        hh = "?" if not np.isfinite(h[i]) else f"{h[i]:.0f}"
        toks.append(f"{step[i]}:{x[i]}:{SHORT[act[i]]}{'*' if rnd[i] else ''}:{hh}")
    for k in range(0, len(toks), 10):
        print("   " + "  ".join(toks[k:k + 10]))
