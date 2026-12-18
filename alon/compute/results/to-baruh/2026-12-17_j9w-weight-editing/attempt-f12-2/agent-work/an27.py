import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W9=base["9.weight"]; b9=base["9.bias"]
for call in (1,2):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    dy=np.zeros(T.n,int); dy[1:]=r[1:]-r[:-1]
    h=T.h.copy(); h[:,[177,374,149,16]]=0
    qn=h@W9.T+b9; nat=qn[:,4]-qn[:,3]
    for xb in (434,594,722,898):
        m=(np.abs(T.x.astype(int)-xb)<=1)&(T.h[:,349]>3)&(r>=0)
        for name,mm in (("ground",m&(r==66)&(dy==0)),("rising",m&(dy<=-2)),("falling",m&(dy>=2))):
            if mm.sum()==0: continue
            v=T.h[mm,349]
            print(f"call {call} x={xb} {name:8s} n={mm.sum():4d} h349 mean {v.mean():5.1f} q05 {np.quantile(v,.05):5.1f} q25 {np.quantile(v,.25):5.1f} q50 {np.quantile(v,.5):5.1f} q75 {np.quantile(v,.75):5.1f} q95 {np.quantile(v,.95):5.1f} | natural Q4-Q3 mean {nat[mm].mean():5.1f} q10 {np.quantile(nat[mm],.1):5.1f} q90 {np.quantile(nat[mm],.9):5.1f}")
