"""Conv features of trace states (the protected part of the network), for understanding."""
import numpy as np
import torch
import torch.nn.functional as F

from lib import load


def conv_feats(w, maps):
    """maps uint8 (B, 4, 13, 16) -> conv3 output after ReLU (B, 64, 7, 8), numpy"""
    x = torch.from_numpy(maps)
    x = (x.unsqueeze(2) == torch.arange(4, dtype=x.dtype).view(1, 1, -1, 1, 1)).float().flatten(1, 2)
    with torch.no_grad():
        x = F.relu(F.conv2d(x, torch.from_numpy(w["1.weight"]), torch.from_numpy(w["1.bias"]), padding=1))
        x = F.relu(F.conv2d(x, torch.from_numpy(w["3.weight"]), torch.from_numpy(w["3.bias"]), stride=2, padding=1))
    return x.numpy()


def head(w, feats):
    """conv3 features (B, 64, 7, 8) -> (q, hidden)"""
    f = feats.reshape(len(feats), -1)
    h = np.maximum(f @ w["6.weight"].T + w["6.bias"], 0)
    return h @ w["8.weight"].T + w["8.bias"], h


def trace_stacks(t):
    """(stacks (N,4,13,16), valid (N,)): network inputs rebuilt from the trace pictures.
    valid = the 3 earlier pictures are decisions of the same episode."""
    pic, ep = t["picture"], t["episode"]
    n = len(pic)
    out = np.zeros((n, 4, 13, 16), np.uint8)
    valid = np.ones(n, bool)
    for k in range(4):
        idx = np.arange(n) - (3 - k)
        good = (idx >= 0) & (ep[np.maximum(idx, 0)] == ep)
        valid &= good
        out[:, k] = pic[np.maximum(idx, 0)]
    return out, valid


if __name__ == "__main__":
    w = dict(np.load("base.npz"))
    res, t = load(0)
    st, valid = trace_stacks(t)
    f = conv_feats(w, st)
    q, h = head(w, f)
    err = np.abs(q - t["q"]).max(1)
    print("valid states", valid.sum(), "of", len(valid))
    print("max |q - trace q| over valid states:", err[valid].max(), " hidden err:", np.abs(h - t["hidden"])[valid].max())
    print("conv3 feature stats: mean", f.mean(), "frac>0", (f > 0).mean(), "max", f.max())
