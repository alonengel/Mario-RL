import sys; sys.path.insert(0,"work")
from lib import *; from probe import scene
w0 = dict(np.load("base.npz"))
def hid(sc):
    q, h = run(w0, np.stack(sc)); return q, h
print("Static scenes (4 identical frames): Mario at (10,c) on the ground, pipe of height 4 whose left edge is d cells right of Mario (d=1: adjacent). 0 = no pipe")
for unit in (487, 204, 457):
    print(f"unit {unit}: rows = Mario column c (0..9), cols = d (none,1,2,3,4,5)")
    for c in range(0, 10):
        row = []
        for d in (0,1,2,3,4,5):
            extra = []
            if d:
                for cc in (c+d, c+d+1):
                    if cc < 16:
                        for rr in range(7, 11): extra.append((rr, cc, 1))
            q, h = hid([scene([(10,c)]*4, extra=extra)])
            row.append(h[0, unit])
        print(f"  c={c}: " + " ".join(f"{v:6.2f}" for v in row))
# number of active units / sum for the same scenes at d=1
print("active units (count, backbone sum) for Mario at (10,c), pipe adjacent (d=1) and no pipe:")
import edits
for c in range(0,10):
    extra = [(rr, cc, 1) for cc in (c+1, c+2) if cc<16 for rr in range(7,11)]
    q1, h1 = hid([scene([(10,c)]*4, extra=extra)]); q0, h0 = hid([scene([(10,c)]*4)])
    print(f"  c={c}: adjacent: n_active {(h1[0]>0.01).sum():3d} bb {h1[0,edits.BB].sum():6.1f} qmax {q1[0].max():6.1f} best {ACT[int(q1[0].argmax())]:6s} | no pipe: n_active {(h0[0]>0.01).sum():3d} bb {h0[0,edits.BB].sum():6.1f} qmax {q0[0].max():6.1f} best {ACT[int(q0[0].argmax())]}")
