import sys; sys.path.insert(0,'work')
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
F=np.load("work/lab_F.npy"); L=np.load("work/lab_L.npy"); X=np.load("work/lab_X.npy")
def dprime(a,b): return (a.mean(0)-b.mean(0))/np.sqrt((a.var(0)+b.var(0))/2+1e-4)
def show(name,A,B,top=22):
    a=F[A]; b=F[B]; d=dprime(a,b)
    o=np.argsort(-np.abs(d))[:top]
    print(name, "nA",A.sum(),"nB",B.sum())
    for k in o:
        ch,r,c=np.unravel_index(k,(64,7,7))
        print(f"   f{k:4d} ch {ch:2d} r{r} c{c} d'={d[k]:5.2f}  A: mean {a[:,k].mean():5.2f} q10 {np.quantile(a[:,k],.1):5.2f} q50 {np.quantile(a[:,k],.5):5.2f} q90 {np.quantile(a[:,k],.9):5.2f} | B: mean {b[:,k].mean():5.2f} q10 {np.quantile(b[:,k],.1):5.2f} q50 {np.quantile(b[:,k],.5):5.2f} q90 {np.quantile(b[:,k],.9):5.2f}")
show("ground vs airborne", L==0, L>0)
show("falling vs rising", L==2, L==1)
show("falling vs ground", L==2, L==0)
