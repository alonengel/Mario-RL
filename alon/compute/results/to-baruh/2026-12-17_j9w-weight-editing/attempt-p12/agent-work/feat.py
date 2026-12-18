"""Recompute conv features / hidden pre-activations for the states of a trace (analysis only, no game)."""
import numpy as np, torch, torch.nn.functional as F
def stacks(t):
    """(N,4,84,84) uint8 frame stacks rebuilt from the newest pictures; valid[i]=False where older frames are unknown."""
    ep, pic = t["episode"], t["picture"]
    N = len(ep)
    idx = np.arange(N)[:, None] + np.arange(-3, 1)[None, :]
    first = np.zeros(N, int)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e); first[m] = m[0]
    valid = idx[:, 0] >= first
    idx = np.maximum(idx, first[:, None])
    return pic[idx], valid
def conv_feats(w, S, bs=1024):
    out = []
    tw = {k: torch.from_numpy(v) for k, v in w.items()}
    with torch.no_grad():
        for i in range(0, len(S), bs):
            x = torch.from_numpy(S[i:i + bs]).float().div_(255.0)
            x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
            x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
            x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
            out.append(x.numpy())
    return np.concatenate(out)
def head(w, X):
    pre = X @ w["7.weight"].T + w["7.bias"]
    h = np.maximum(pre, 0)
    return h @ w["9.weight"].T + w["9.bias"], h, pre
if __name__ == "__main__":
    import sys
    call = sys.argv[1]
    t = np.load(f"log/calls/{call}/trace.npz")
    w = dict(np.load(f"log/calls/{call}/weights.npz"))
    S, valid = stacks(t)
    X = conv_feats(w, S)
    q, h, pre = head(w, X)
    err = np.abs(q - t["q"])[valid].max()
    print("rows", len(X), "valid", valid.sum(), "max |q - trace q| on valid rows:", err)
    print("argmax agreement on valid:", (q.argmax(1) == t["q"].argmax(1))[valid].mean())
    np.save(f"work/X_{call}.npy", X.astype(np.float32)); np.save(f"work/valid_{call}.npy", valid)
    print("conv feature stats: mean", X.mean(), "frac>0", (X > 0).mean(), "max", X.max())
