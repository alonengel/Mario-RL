"""Last decisions of died games near pipes: base greedy vs variants V1 (R+A) and V2 (all right)."""
import json
import numpy as np
from common import NAMES, ROOT
from evaltool import evaluate, data

SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
d = data()
w = d["w"]
x, ep, step, act, rnd = d["x"], d["ep"], d["step"], d["act"], d["rnd"]
Qb = d["Qb"]
U = [322, 349, 367, 379]
S = d["Hb"][:, U].sum(1)


def variant(rows, delta):
    wn = {k: v.copy() for k, v in w.items()}
    for r in rows:
        for h in U:
            wn["9.weight"][r, h] += np.float32(delta)
    return evaluate(wn, "", verbose=False)["gn"]


g1 = variant([2], 0.05)
g2 = variant([1, 2, 3, 4], 0.05)
gb = Qb.argmax(1)
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
for r in res["episodes"]:
    if r["end"] != "died" or r["max_x"] < 600:
        continue
    e = r["episode"]
    m = np.flatnonzero(ep == e)[-16:]
    print(f"\n=== ep {e} max_x {r['max_x']} len {r['length']}")
    print("   step:   " + " ".join(f"{step[i]:>5d}" for i in m))
    print("   x:      " + " ".join(f"{x[i]:>5d}" for i in m))
    print("   maxQ:   " + " ".join(f"{Qb[i].max():5.0f}" for i in m))
    print("   S:      " + " ".join(f"{S[i]:5.0f}" for i in m))
    print("   taken:  " + " ".join(f"{SHORT[act[i]] + ('*' if rnd[i] else ''):>5s}" for i in m))
    print("   base:   " + " ".join(f"{SHORT[gb[i]]:>5s}" for i in m))
    print("   V1 R+A: " + " ".join(f"{SHORT[g1[i]]:>5s}" for i in m))
    print("   V2 all: " + " ".join(f"{SHORT[g2[i]]:>5s}" for i in m))
