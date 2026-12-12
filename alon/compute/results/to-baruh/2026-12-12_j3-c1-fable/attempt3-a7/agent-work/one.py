import sys
import numpy as np
from PIL import Image
np.set_printoptions(linewidth=400)
call=int(sys.argv[1]); e=int(sys.argv[2]); s=int(sys.argv[3])
t=np.load(f"log/calls/{call:03d}/trace.npz")
i=np.where((t["episode"]==e)&(t["step"]==s))[0][0]
p=t["picture"][i]
Image.fromarray(p).resize((84*8,84*8),Image.NEAREST).save(sys.argv[4])
for r in range(40,84):
    print(f"{r:2d} "+" ".join(f"{v:3d}" for v in p[r,20:70]))
