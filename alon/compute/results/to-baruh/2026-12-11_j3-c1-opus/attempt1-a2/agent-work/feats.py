# Rebuild 4-frame inputs from a trace and compute conv3 features with the protected layers (same math as forward()).
import numpy as np, torch, torch.nn.functional as F

def load_w(path="base.npz"):
    return {k: torch.from_numpy(v.copy()) for k, v in np.load(path).items()}

def conv_feats(w, x):
    x = x.float().div_(255.0)
    for i, stride in ((0, 4), (2, 2)):
        x = F.relu(F.conv2d(F.pixel_unshuffle(x, stride), w[f"{i}.conv.weight"], w[f"{i}.conv.bias"]))
    return F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)

def stacks(trace):
    """indices of decisions whose 4 frames are all in the trace (step >= 3 within the episode), and the stacks"""
    ep = trace["episode"]; pics = trace["picture"]
    ok = np.zeros(len(ep), bool)
    for i in range(3, len(ep)):
        ok[i] = ep[i - 3] == ep[i]
    idx = np.flatnonzero(ok)
    X = np.stack([pics[idx - 3], pics[idx - 2], pics[idx - 1], pics[idx]], axis=1)
    return idx, X

def all_feats(trace, w, bs=512):
    idx, X = stacks(trace)
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            out.append(conv_feats(w, torch.from_numpy(X[s:s + bs])).numpy())
    return idx, np.concatenate(out)

if __name__ == "__main__":
    import sys
    call = sys.argv[1]
    t = dict(np.load(f"log/calls/{call}/trace.npz"))
    w = load_w()
    idx, Fe = all_feats(t, w)
    np.savez_compressed(f"work/feats_{call}.npz", idx=idx, F=Fe.astype(np.float16))
    W7, b7 = w["7.weight"].numpy(), w["7.bias"].numpy()
    pre = Fe @ W7.T + b7
    h = np.maximum(pre, 0)
    print("decisions with full stacks:", len(idx), "of", len(t["episode"]))
    print("max |hidden - recorded|:", np.abs(h - t["hidden"][idx].astype(np.float32)).max())
    W9, b9 = w["9.weight"].numpy(), w["9.bias"].numpy()
    qq = h @ W9.T + b9
    print("max |q - recorded|:", np.abs(qq - t["q"][idx]).max())
    print("feature sparsity: frac>0 = %.3f" % (Fe > 0).mean())
