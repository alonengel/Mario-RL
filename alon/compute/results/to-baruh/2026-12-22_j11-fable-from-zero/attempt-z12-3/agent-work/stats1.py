"""Statistics of a trace: where Mario's feet are on the map, speed per decision, enemy speeds."""
import sys
import numpy as np
t = np.load(f"log/calls/{int(sys.argv[1]):03d}/trace.npz")
pic, ep, x = t["picture"], t["episode"], t["x_before"]
rows, cols = [], []
for m in pic:
    rr, cc = np.nonzero(m == 3)
    if len(rr):
        i = int(np.argmax(rr)); rows.append(int(rr[i])); cols.append(int(cc[i]))
print("feet column counts:", dict(zip(*np.unique(cols, return_counts=True))))
print("feet row counts:", dict(zip(*np.unique(rows, return_counts=True))))
big = sum(int((m == 3).sum() > 1) for m in pic)
print("decisions with big Mario:", big, "of", len(pic))
dx = np.diff(x)[np.diff(ep) == 0]
print("dx per decision counts:", dict(zip(*np.unique(dx, return_counts=True))))
