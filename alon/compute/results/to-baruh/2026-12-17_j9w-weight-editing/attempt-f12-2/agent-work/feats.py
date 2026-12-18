# compute and cache pre-activations of Linear 7 for all rows with full stacks (base weights), for analysis
import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np, torch
call=sys.argv[1]
T=Trace(call)
w=dict(np.load("base.npz"))
idx=np.flatnonzero(T.full)
W7=torch.from_numpy(w["7.weight"]); b7=torch.from_numpy(w["7.bias"])
pre=np.zeros((T.n,512),np.float32)
feats=np.zeros((T.n,3136),np.float16)
with torch.no_grad():
    for s in range(0,len(idx),512):
        ii=idx[s:s+512]
        f=conv_feats(w,T.stacks(ii))
        pre[ii]=(f@W7.T+b7).numpy()
        feats[ii]=f.numpy().astype(np.float16)
# check against recorded hidden
h=np.maximum(pre[idx],0)
err=np.abs(h-T.h[idx])
print("max err vs recorded hidden:", err.max(), "mean", err.mean())
np.save(f"work/pre_{int(call):03d}.npy", pre)
np.save(f"work/feats_{int(call):03d}.npy", feats)
print("saved", pre.shape)
