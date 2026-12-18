import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np, hashlib
np.set_printoptions(precision=2, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
P=[];L=[];X=[];seen=set();FE=[]
for call in (0,1,2):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy")
    F=np.load(f"work/feats_{call:03d}.npy")
    r=Y[:,0].astype(int); c=Y[:,1].astype(int)
    same=np.zeros(T.n,bool); same[1:]=T.ep[1:]==T.ep[:-1]
    dy=np.zeros(T.n,int); dy[1:]=r[1:]-r[:-1]
    dc=np.zeros(T.n,int); dc[1:]=np.abs(c[1:]-c[:-1])
    valid=(r>=0)&(c>=18)&(c<=45)&same&(np.roll(r,1)>=0)&(dc<=3)&T.full
    dyp=np.roll(dy,1); validp=np.roll(valid,1)
    V=T.q.max(1)
    lab=np.full(T.n,-1)
    lab[valid&validp&(dy==0)&(dyp==0)]=0          # ground (or standing on something)
    lab[valid&(dy<=-2)]=1                          # rising
    lab[valid&(dy>=2)]=2                           # falling
    for i in np.flatnonzero((lab>=0)&(V>40)):
        hsh=hashlib.md5(T.pic[i-3:i+1].tobytes()).digest()
        if hsh in seen: continue
        seen.add(hsh)
        FE.append(F[i]); L.append(lab[i]); X.append((call,T.ep[i],T.st[i],T.x[i],r[i]))
FE=np.array(FE,np.float32); L=np.array(L); X=np.array(X)
print("states: ground",(L==0).sum(),"rising",(L==1).sum(),"falling",(L==2).sum())
pre=FE@W7.T+b7
np.save("work/lab_F.npy",FE); np.save("work/lab_L.npy",L); np.save("work/lab_X.npy",X)
def dprime(a,b):
    return (a.mean(0)-b.mean(0))/np.sqrt((a.var(0)+b.var(0))/2+1e-6)
for name,A,B in (("falling vs ground",2,0),("falling vs rising",2,1),("rising vs ground",1,0)):
    d=dprime(pre[L==A],pre[L==B])
    o=np.argsort(-np.abs(d))[:12]
    print(name)
    for u in o:
        a=pre[L==A,u]; b=pre[L==B,u]
        print(f"   unit {u:3d} d'={d[u]:5.2f}  A: mean {a.mean():6.1f} sd {a.std():5.1f} q10 {np.quantile(a,.1):6.1f} q90 {np.quantile(a,.9):6.1f} | B: mean {b.mean():6.1f} sd {b.std():5.1f} q10 {np.quantile(b,.1):6.1f} q90 {np.quantile(b,.9):6.1f}")
