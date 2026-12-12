import sys
import numpy as np
from PIL import Image, ImageDraw
# usage: cmp.py call out ep:x ep:x ...
call=int(sys.argv[1]); out=sys.argv[2]
t=np.load(f"log/calls/{call:03d}/trace.npz")
k=6
ims=[]
for a in sys.argv[3:]:
    e,x=a.split(":"); e=int(e); x=int(x)
    idx=np.where(t["episode"]==e)[0]
    i=idx[np.argmin(np.abs(t["x_before"][idx]-x))]
    q=t["q"][i]
    print(a, "step", t["step"][i], "x", t["x_before"][i], "d %.2f"%(q[1]-q[0]), "act", t["action"][i])
    im=Image.fromarray(t["picture"][i]).resize((84*k,84*k),Image.NEAREST)
    d=ImageDraw.Draw(im); d.text((2,2),f"ep{e} s{t['step'][i]} x{t['x_before'][i]} d{q[1]-q[0]:+.2f}",fill=255)
    ims.append(im)
W=Image.new("L",(len(ims)*(84*k+4),84*k),0)
for j,im in enumerate(ims): W.paste(im,(j*(84*k+4),0))
W.save(out)
