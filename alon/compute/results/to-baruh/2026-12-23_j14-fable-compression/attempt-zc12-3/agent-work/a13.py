import sys, numpy as np
sys.path.insert(0, "work")
from util import *
call = 0
t = load(call); S = np.load(f"work/S{call}.npy"); M = np.load(f"work/M{call}.npy"); E = np.load(f"work/E{call}.npy")
x = t["x_before"]; ep = t["episode"]; st = t["step"]
import json
res = json.load(open(f"log/calls/{call:03d}/result.json"))["episodes"]
np.set_printoptions(linewidth=250, precision=1, suppress=True)
SC = 256 / 84.0
print("ep  end  maxx | first step where S>=120 | goomba world x at that step .. | last frames: (step, x, S, h, enemy gap px) ")
for e in range(30):
    m = np.flatnonzero(ep == e)
    gx = S[m] + E[m, 1] * SC
    good = (E[m, 2] > 400) & (E[m, 0] >= 66)
    # goomba world x as function of camera
    line = []
    for s0 in (100, 130, 160, 190):
        j = np.flatnonzero((S[m] >= s0) & good)
        line.append(f"S{s0}:" + (f"{gx[j[0]]:.0f}@S{S[m][j[0]]:.0f}" if len(j) else "--"))
    tail = [(int(st[i]), int(x[i]), round(float(S[i])), int(67 - M[i, 0]), round(float((E[i, 1] - M[i, 1]) * SC)) if E[i, 2] > 400 else None, int(t["action"][i])) for i in m[-6:]]
    print(e, res[e]["end"], res[e]["max_x"], " ".join(line), tail)
