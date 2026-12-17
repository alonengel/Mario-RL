import sys
import numpy as np
sys.path.insert(0, "work")
from png import save_png, grid
call, e, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ncol = int(sys.argv[5]) if len(sys.argv) > 5 else 4
crop = sys.argv[6] if len(sys.argv) > 6 else None   # "r0:r1,c0:c1"
t = np.load(f"log/calls/{call}/trace.npz")
ep, st, xb, act, pic, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["picture"], t["random"]
idx = np.flatnonzero((ep == e) & (st >= s0))[:n]
frames = [pic[i] for i in idx]
if crop:
    r, c = crop.split(",")
    r0, r1 = map(int, r.split(":")); c0, c1 = map(int, c.split(":"))
    frames = [f[r0:r1, c0:c1] for f in frames]
img = grid(frames, ncol=ncol, scale=6 if crop else 4)
out = f"work/zoom_{call}_ep{e}_s{s0}.png"
save_png(out, img)
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
print(out)
for i in idx:
    print(f"step {st[i]} x {xb[i]} act {names[act[i]]}{' RAND' if rnd[i] else ''}")
