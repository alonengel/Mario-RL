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
SP=[254,43,482,503,496,220,319,500,311,450,266,138,435,504,151,390,109,113,209,7]
w1,kinks=pwl_on_unit({k:v.copy() for k,v in w0.items()}, SP, TALL_POINTS)
def f(h): return sum(s*max(h-t,0) for t,s in kinks)
print("f at", [(h, round(f(h),2)) for h in (12,13,16,20.25,20.5,20.75,22,23.25,23.5,25,25.75,27,29,32,34,37,38.5,45)])
full=T.full; idx=np.flatnonzero(full)
def q(w):
    h=np.maximum(feats[full]@w["7.weight"].T+w["7.bias"],0); return h@w["9.weight"].T+w["9.bias"]
q0=q(w0); q1=q(w1); a0=q0.argmax(1); a1=q1.argmax(1); V=q0.max(1)
print("decisions changed:", int((a0!=a1).sum()), "of", len(a0), "| V>=40 changed:", int(((a0!=a1)&(V>=40)).sum()))
for xb in (434,594,722,898):
    for name,cond in (("ground",(r==66)&(dy==0)),("rising",dy<=-2),("falling",dy>=2)):
        m=full&(np.abs(T.x.astype(int)-xb)<=1)&(T.h[:,349]>3)&(r>=0)&cond
        jj=np.flatnonzero(m[idx])
        if len(jj)==0: continue
        print(f"x={xb} {name:8s} n={len(jj):4d} old (3,4) {np.bincount(a0[jj],minlength=12)[[3,4]]}  new (3,4) {np.bincount(a1[jj],minlength=12)[[3,4]]}  min new Q4-Q3 {np.min(q1[jj,4]-q1[jj,3]):.1f} median {np.median(q1[jj,4]-q1[jj,3]):.1f}")
def seq(ep, x0):
    sel=[j for j in range(len(idx)) if T.ep[idx[j]]==ep and abs(int(T.x[idx[j]])-x0)<=1 and T.h[idx[j],349]>3]
    if not sel: return
    print(f"ep {ep} x={x0}: old "+"".join(f"{a:x}" for a in a0[sel][:70])); print(f"            new "+"".join(f"{a:x}" for a in a1[sel][:70]))
    print("            r   "+"".join("g" if r[idx[j]]==66 else ("^" if dy[idx[j]]<=-2 else ("v" if dy[idx[j]]>=2 else "-")) for j in sel[:70]))
for ep,x0 in ((19,722),(13,722),(1,722),(7,722),(16,722),(18,898),(15,722),(2,722),(5,722),(6,594),(21,594),(22,594),(26,594),(12,594),(17,594)): seq(ep,x0)
