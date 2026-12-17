import sys, json
import numpy as np
sys.path.insert(0, "work")
from png import save_png, grid
call, ep_list, nlast = sys.argv[1], [int(e) for e in sys.argv[2].split(",")], int(sys.argv[3])
start = int(sys.argv[4]) if len(sys.argv) > 4 else None
t = np.load(f"log/calls/{call}/trace.npz")
ep, st, xb, act, pic = t["episode"], t["step"], t["x_before"], t["action"], t["picture"]
for e in ep_list:
    idx = np.flatnonzero(ep == e)
    sel = idx[-nlast:] if start is None else idx[(st[idx] >= start)][:nlast]
    frames = [pic[i] for i in sel]
    img = grid(frames, ncol=8, scale=3)
    out = f"work/img_{call}_ep{e}{'' if start is None else '_s'+str(start)}.png"
    save_png(out, img)
    print(out, "steps", st[sel[0]], "-", st[sel[-1]], "x", list(xb[sel]), "act", list(act[sel]))
