import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import labels
np.set_printoptions(linewidth=250, suppress=True, precision=2)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = load_trace(call)
loc = np.load(f"work/loc{call:03d}.npy")
lab, dy = labels(t, loc)
code = t["hidden"][:, :32]
y = loc[:, 0]
good = loc[:, 2] < 8
print("n good", good.sum(), "of", len(good))
print("dim   mean_ground mean_rise mean_fall | std_g std_r std_f | corr(y) corr(dy) | d'(fall vs rest) d'(air vs ground)")
for d in range(32):
    c = code[good, d]; l = lab[good]
    mg, mr, mf = (c[l == k].mean() for k in range(3))
    sg, sr, sf = (c[l == k].std() for k in range(3))
    cy = np.corrcoef(c, y[good])[0, 1]; cdy = np.corrcoef(c, dy[good])[0, 1]
    rest = c[l != 2]
    dfall = (mf - rest.mean()) / np.sqrt((sf**2 + rest.std()**2) / 2)
    air = c[l != 0]
    dair = (air.mean() - mg) / np.sqrt((air.std()**2 + sg**2) / 2)
    print(f"{d:3d}   {mg:6.2f} {mr:6.2f} {mf:6.2f} | {sg:5.2f} {sr:5.2f} {sf:5.2f} | {cy:6.2f} {cdy:6.2f} | {dfall:6.2f} {dair:6.2f}")
