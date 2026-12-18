import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from lib import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=2
T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
dy=np.zeros(T.n,int); dy[1:]=r[1:]-r[:-1]
feats=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
w0=dict(np.load(f"log/calls/{call:03d}/weights.npz"))
# choose spare units: dead in all three traces
dead=None
for c in (0,1,2):
    t=Trace(c); d=(t.h>0).mean(0)==0
    dead=d if dead is None else dead&d
pre=feats[T.full]@w0["7.weight"].T+w0["7.bias"]
mx=pre.max(0)
cand=[u for u in np.argsort(mx) if dead[u] and u not in (177,374,149,16)]
print("spare candidates (most negative max pre):", cand[:24], mx[cand[:24]])
sp=cand[:20]
w1,kinks=circuit_tall({k:v.copy() for k,v in w0.items()}, spares_gate=tuple(sp[:2]), spares_wave=sp[2:20])
print("kinks:", [(round(a,2),round(b,1)) for a,b in kinks], "n", len(kinks))
# wave shape check
def wave(h): return sum(s*max(h-t,0) for t,s in kinks)
print("wave at", [(h, round(wave(h),2)) for h in (19,20.5,21,22,23,23.25,23.5,24.5,25.5,26,27,28.5,30,31,33.5,36,38,39,45)])
full=T.full; idx=np.flatnonzero(full)
def q(w):
    h=np.maximum(feats[full]@w["7.weight"].T+w["7.bias"],0); return h@w["9.weight"].T+w["9.bias"]
q0=q(w0); q1=q(w1); a0=q0.argmax(1); a1=q1.argmax(1); V=q0.max(1)
print("decisions changed:", int((a0!=a1).sum()), "of", len(a0), "| V>=40 changed:", int(((a0!=a1)&(V>=40)).sum()))
for j in np.flatnonzero((a0!=a1)&(V>=40))[:20]:
    i=idx[j]; print(f"   ep {T.ep[i]} st {T.st[i]} x {T.x[i]} V {V[j]:.1f} {a0[j]}->{a1[j]} h349 {T.h[i,349]:.1f} h379 {T.h[i,379]:.1f}")
for xb in (594,722,898):
    for name,cond in (("ground",(r==66)&(dy==0)),("rising",dy<=-2),("falling",dy>=2)):
        m=full&(np.abs(T.x.astype(int)-xb)<=1)&(T.h[:,349]>3)&(r>=0)&cond
        jj=np.flatnonzero(m[idx])
        if len(jj)==0: continue
        print(f"x={xb} {name:8s} n={len(jj):4d} old acts {np.bincount(a0[jj],minlength=12)[[3,4]]} (3,4)  new acts {np.bincount(a1[jj],minlength=12)[[3,4]]} other new {len(jj)-np.bincount(a1[jj],minlength=12)[[3,4]].sum()}")
def seq(ep, x0):
    sel=[j for j in range(len(idx)) if T.ep[idx[j]]==ep and abs(int(T.x[idx[j]])-x0)<=1 and T.h[idx[j],349]>3]
    print(f"ep {ep} x={x0}: old "+"".join(f"{a:x}" for a in a0[sel][:70])); print(f"            new "+"".join(f"{a:x}" for a in a1[sel][:70]))
    print("            r   "+"".join("g" if r[idx[j]]==66 else ("^" if dy[idx[j]]<=-2 else ("v" if dy[idx[j]]>=2 else "-")) for j in sel[:70]))
for ep,x0 in ((19,722),(13,722),(1,722),(7,722),(16,722),(18,898),(15,722),(3,722),(2,722),(2,898),(5,722)): seq(ep,x0)
