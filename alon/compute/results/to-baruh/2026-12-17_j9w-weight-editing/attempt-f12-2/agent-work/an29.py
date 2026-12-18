import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
for call in (1,2):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    dy=np.zeros(T.n,int); dy[1:]=r[1:]-r[:-1]
    F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    p379=F@W7[379]+b7[379]; p349=F@W7[349]+b7[349]
    V=T.q.max(1); full=T.full
    for kk in (2.0,3.0):
        S=kk*p379+p349
        print(f"call {call}  S = {kk}*pre379 + pre349")
        for name,m in (("tall rising",full&((np.abs(T.x.astype(int)-722)<=1)|(np.abs(T.x.astype(int)-898)<=1))&(dy<=-2)&(T.h[:,349]>3)),
                       ("tall ground",full&((np.abs(T.x.astype(int)-722)<=1)|(np.abs(T.x.astype(int)-898)<=1))&(r==66)&(dy==0)&(T.h[:,349]>3)),
                       ("tall falling",full&((np.abs(T.x.astype(int)-722)<=1)|(np.abs(T.x.astype(int)-898)<=1))&(dy>=2)&(T.h[:,349]>3)),
                       ("pipe2 ground",full&(np.abs(T.x.astype(int)-594)<=1)&(r==66)&(dy==0)&(T.h[:,349]>3)),
                       ("pipe2 rising",full&(np.abs(T.x.astype(int)-594)<=1)&(dy<=-2)&(T.h[:,349]>3)),
                       ("V>=40 all",full&(V>=40)),("V>=70 all",full&(V>=70)),("V 20-40",full&(V>=20)&(V<40))):
            if m.sum()==0: continue
            print(f"   {name:13s} n={m.sum():5d} S q01 {np.quantile(S[m],.01):6.1f} q05 {np.quantile(S[m],.05):6.1f} q25 {np.quantile(S[m],.25):6.1f} q50 {np.quantile(S[m],.5):6.1f} q75 {np.quantile(S[m],.75):6.1f} q95 {np.quantile(S[m],.95):6.1f} q99 {np.quantile(S[m],.99):6.1f} max {S[m].max():6.1f} | pre379 q05 {np.quantile(p379[m],.05):5.1f} q50 {np.quantile(p379[m],.5):5.1f} q95 {np.quantile(p379[m],.95):5.1f}")
