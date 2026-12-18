import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(1)
base=dict(np.load("base.npz")); W9=base["9.weight"]; b9=base["9.bias"]
def run(ep,x0,lo=0,hi=200):
    m=(T.ep==ep)&(np.abs(T.x.astype(int)-x0)<=1)&(T.h[:,177]>2)
    idx=np.flatnonzero(m)[lo:hi]
    h=T.h[idx].copy(); h[:,[177,374]]=0
    qn=h@W9.T+b9
    print(f"ep {ep} x={x0}")
    print("  act :", "".join(f"{a:x}" for a in T.a[idx]))
    print("  rnd :", "".join("*" if r else "." for r in T.rnd[idx]))
    print("  h349:", T.h[idx,349])
    print("  nat Q4-Q3:", qn[:,4]-qn[:,3])
    print("  nat Q2-Q3:", qn[:,2]-qn[:,3])
run(2,721); run(15,722,0,60); run(18,898)
