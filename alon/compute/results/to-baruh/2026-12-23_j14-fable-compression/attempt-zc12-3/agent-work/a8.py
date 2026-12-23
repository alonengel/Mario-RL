import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = load(call); S = np.load(f"work/S{call}.npy"); M = np.load(f"work/M{call}.npy"); E = np.load(f"work/E{call}.npy")
code = t["hidden"][:, :32]
ep = t["episode"]; same = np.r_[False, ep[1:] == ep[:-1]]
row = M[:, 0]; h = 67 - row
vy = np.r_[0, row[1:] - row[:-1]]; vy[~same] = 0
dx = np.r_[0, t["x_before"][1:] - t["x_before"][:-1]]; dx[~same] = 0
x = t["x_before"]
air = h > 1.5
ground = same & (h <= 1.5) & (np.abs(vy) < 0.5)
rising = same & air & (vy < -0.5); falling = same & air & (vy > 0.5)
top = same & air & (np.abs(vy) <= 0.5)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def dprime(a, b):
    ma, mb = code[a].mean(0), code[b].mean(0)
    s = np.sqrt((code[a].var(0) + code[b].var(0)) / 2)
    return (ma - mb) / s
for name, reg in (("x<230 (before the goomba is near)", x < 230), ("all", x > -1), ("moving right dx>=8", dx >= 8)):
    print("==", name, "ground", (ground & reg).sum(), "rising", (rising & reg).sum(), "falling", (falling & reg).sum(), "top", (top & reg).sum())
    print("dim            ", np.arange(32))
    print("rising-ground  ", dprime(rising & reg, ground & reg))
    print("falling-ground ", dprime(falling & reg, ground & reg))
    print("falling-rising ", dprime(falling & reg, rising & reg))
    print("air-ground     ", dprime(same & air & reg, ground & reg))
