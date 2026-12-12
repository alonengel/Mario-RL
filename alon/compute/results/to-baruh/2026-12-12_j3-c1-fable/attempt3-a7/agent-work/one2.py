import sys
import numpy as np
np.set_printoptions(linewidth=400)
call=int(sys.argv[1]); e=int(sys.argv[2]); s=int(sys.argv[3])
t=np.load(f"log/calls/{call:03d}/trace.npz")
i=np.where((t["episode"]==e)&(t["step"]==s))[0][0]
p=t["picture"][i].astype(int)
m=np.abs(p-137)>6
m[:9]=False
rows=np.where(m[:72].any(1))[0]
for r in rows:
    cs=np.where(m[r])[0]
    print(r, [(int(c), int(p[r,c])) for c in cs])
