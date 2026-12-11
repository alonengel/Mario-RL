"""Rebuild the 4-picture input of every recorded decision and compute the protected conv features (3136)."""
import numpy as np, torch, torch.nn.functional as F

def load_w(path):
    with np.load(path) as z:
        return {k: torch.from_numpy(z[k].copy()) for k in z.files}

def conv_features(w, x):
    """uint8 (B,4,84,84) -> (B,3136) exactly as forward() before Linear 7."""
    x = x.float().div_(255.0)
    for i, stride in ((0, 4), (2, 2)):
        x = F.relu(F.conv2d(F.pixel_unshuffle(x, stride), w[f"{i}.conv.weight"], w[f"{i}.conv.bias"]))
    return F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)

def stacks(trace):
    """indices of decisions with 3 earlier recorded decisions in the same episode, and their (N,4,84,84) inputs"""
    ep, st, pic = trace["episode"], trace["step"], trace["picture"]
    ok = np.zeros(len(ep), bool)
    ok[3:] = (ep[3:] == ep[:-3]) & (st[3:] == st[:-3] + 3)
    idx = np.flatnonzero(ok)
    X = np.stack([pic[idx - 3], pic[idx - 2], pic[idx - 1], pic[idx]], axis=1)
    return idx, X

def compute(call, wpath="<packet>/base.npz", out=None):
    t = dict(np.load(f"<packet>/log/calls/{call}/trace.npz"))
    w = load_w(wpath)
    idx, X = stacks(t)
    feats = []
    with torch.no_grad():
        for s in range(0, len(idx), 512):
            feats.append(conv_features(w, torch.from_numpy(X[s:s + 512])).numpy())
    Fm = np.concatenate(feats)
    if out:
        np.savez_compressed(out, idx=idx, feats=Fm.astype(np.float32))
    return t, idx, Fm

if __name__ == "__main__":
    import sys
    call = sys.argv[1]
    t, idx, Fm = compute(call, out=f"<packet>/work/feats_{call}.npz")
    w = {k: v.numpy() for k, v in load_w("<packet>/base.npz").items()}
    h = np.maximum(Fm @ w["7.weight"].T + w["7.bias"], 0)
    rec = t["hidden"][idx].astype(np.float32)
    print("decisions", len(t["episode"]), "rebuilt", len(idx))
    print("max |hidden rebuilt - recorded| =", np.abs(h - rec).max(), " mean", np.abs(h - rec).mean())
    q = h @ w["9.weight"].T + w["9.bias"]
    print("max |q rebuilt - recorded| =", np.abs(q - t["q"][idx]).max())
