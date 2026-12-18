import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
G=[];Ai=[];Gf=[];Af=[]
for call in (0,4):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    pre=F@W7.T+b7
    x=T.x.astype(int)
    for t in range(4,T.n-1):
        if not (T.ep[t-1]==T.ep[t]==T.ep[t+1] and T.full[t-1]): continue
        if T.q[t].max()<50: continue
        dx1=x[t]-x[t-1]; dx2=x[t+1]-x[t]
        if dx1<8 or dx2<8: continue
        rough=pre[t]-(pre[t-1]+pre[t+1])/2
        roughf=F[t]-(F[t-1]+F[t+1])/2
        if r[t-1]==66 and r[t]==66 and r[t+1]==66: G.append(rough); Gf.append(roughf)
        elif 0<=r[t-1]<60 and 0<=r[t]<60 and 0<=r[t+1]<60: Ai.append(rough); Af.append(roughf)
G=np.array(G); Ai=np.array(Ai); Gf=np.array(Gf); Af=np.array(Af)
print("ground triples", len(G), "air triples", len(Ai))
rg=np.abs(G).mean(0); ra=np.abs(Ai).mean(0)
o=np.argsort(-(rg-ra))[:15]
print("hidden pre-activations: roughness ground vs air (largest ground excess)")
for u in o: print(f"  u{u:3d} ground {rg[u]:5.2f} air {ra[u]:5.2f} ratio {rg[u]/(ra[u]+1e-6):4.1f}")
rgf=np.abs(Gf).mean(0); raf=np.abs(Af).mean(0)
o=np.argsort(-(rgf-raf))[:15]
print("conv features: roughness ground vs air")
for k in o:
    ch,rr,cc=np.unravel_index(k,(64,7,7)); print(f"  ch {ch} r{rr} c{cc} ground {rgf[k]:5.2f} air {raf[k]:5.2f}")
