# Recompute conv features (the 3136 inputs of Linear 7) for all recorded states of a call. Offline analysis only.
import numpy as np, torch, torch.nn.functional as F, sys
call = sys.argv[1] if len(sys.argv)>1 else "000"
t = np.load("log/calls/%s/trace.npz"%call)
w = dict(np.load("base.npz"))
tw = {k: torch.from_numpy(v) for k,v in w.items()}
ep, st, pic = t["episode"], t["step"], t["picture"]
N = len(ep)
# stack for decision i = pictures i-3..i (same episode). valid only if i-3 is in the same episode
idx = np.arange(N)
valid = np.zeros(N, bool); valid[3:] = ep[3:]==ep[:-3]
stacks_idx = np.stack([idx-3, idx-2, idx-1, idx], 1)
feats = np.zeros((N, 3136), np.float16)
hid = np.zeros((N, 512), np.float32)
torch.set_num_threads(4)
with torch.no_grad():
    for s in range(0, N, 1024):
        ii = np.flatnonzero(valid[s:s+1024]) + s
        if len(ii)==0: continue
        x = torch.from_numpy(pic[stacks_idx[ii]]).float().div_(255.0)
        x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
        x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
        x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
        h = F.relu(F.linear(x, tw["7.weight"], tw["7.bias"]))
        feats[ii] = x.numpy().astype(np.float16); hid[ii] = h.numpy()
rec = t["hidden"].astype(np.float32)
err = np.abs(hid[valid]-rec[valid]).max()
print("valid", valid.sum(), "of", N, " max |hidden - recorded| =", err)
np.savez("work/feat_%s.npz"%call, feats=feats, valid=valid)
