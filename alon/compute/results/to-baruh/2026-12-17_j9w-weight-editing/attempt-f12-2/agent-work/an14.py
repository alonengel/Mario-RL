import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
call=int(sys.argv[1])
T=Trace(call)
print("wall encounters (runs of >=2 decisions at the same x with gate unit 177 on):")
for ep in range(30):
    rows=np.flatnonzero(T.ep==ep)
    x=T.x[rows]; a=T.a[rows]; g=T.h[rows,177]
    i=0; out=[]
    while i<len(rows):
        j=i
        while j+1<len(rows) and abs(int(x[j+1])-int(x[i]))<=1: j+=1
        if j-i>=2 and g[i:j+1].max()>2:
            s="".join(f"{v:x}" for v in a[i:j+1])
            # what happened next: x after 12 decisions
            k=min(j+12,len(rows)-1)
            out.append(f"x={x[i]} n={j-i+1} acts={s[:70]} -> x after 12: {x[k]}")
        i=j+1
    e=T.result['episodes'][ep]
    print(f"ep {ep} (max {e['max_x']} {e['end']}):")
    for o in out: print("    ",o)
