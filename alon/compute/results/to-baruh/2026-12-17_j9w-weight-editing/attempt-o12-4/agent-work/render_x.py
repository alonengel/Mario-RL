"""Render frames of one episode between two x positions: render_x.py CALL EP X0 X1 [crop]"""
import sys
import numpy as np
sys.path.insert(0, "work")
from png import save_png, grid

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
call, e, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
crop = sys.argv[5] if len(sys.argv) > 5 else None
t = np.load("log/calls/" + call + "/trace.npz")
ep, st, xb, act, pic, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["picture"], t["random"]
idx = np.flatnonzero((ep == e) & (xb >= x0) & (xb <= x1))
frames = [pic[i] for i in idx]
if crop:
    r, c = crop.split(",")
    r0, r1 = map(int, r.split(":"))
    c0, c1 = map(int, c.split(":"))
    frames = [f[r0:r1, c0:c1] for f in frames]
img = grid(frames, ncol=5, scale=4)
out = "work/x_%s_ep%d_%d.png" % (call, e, x0)
save_png(out, img)
print(out, " ".join("s%d:x%d:%s%s" % (st[i], xb[i], names[act[i]], "*" if rnd[i] else "") for i in idx))
