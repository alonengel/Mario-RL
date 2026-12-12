import sys
import numpy as np
call=int(sys.argv[1]); e=int(sys.argv[2]); s=int(sys.argv[3]); r0,r1,c0,c1=[int(a) for a in sys.argv[4:8]]
t=np.load(f"log/calls/{call:03d}/trace.npz")
i=np.where((t["episode"]==e)&(t["step"]==s))[0][0]
p=t["picture"][i]
print("x", t["x_before"][i])
print("    "+" ".join(f"{c:3d}" for c in range(c0,c1)))
for r in range(r0,r1):
    print(f"{r:2d}: "+" ".join(f"{v:3d}" for v in p[r,c0:c1]))
