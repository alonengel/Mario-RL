"""Recompute conv3 features (the 3136 inputs of Linear 7) for every decision of a trace whose 4-picture
stack can be rebuilt from the trace (index >= 3 inside the episode). Saves work/feat_CALL.npz:
  feat (N, 3136) float16, valid (N,) bool.  Checks against the recorded hidden activations."""
import sys
import numpy as np
import torch
import torch.nn.functional as F


def conv_features(w, stacks_u8):
    x = torch.from_numpy(stacks_u8).float().div_(255.0)
    for i, stride in ((0, 4), (2, 2)):
        x = F.relu(F.conv2d(F.pixel_unshuffle(x, stride), torch.from_numpy(w[f"{i}.conv.weight"]), torch.from_numpy(w[f"{i}.conv.bias"])))
    x = F.relu(F.conv2d(x, torch.from_numpy(w["4.weight"]), torch.from_numpy(w["4.bias"]))).flatten(1)
    return x


def stacks_of(t):
    ep, pic = t["episode"], t["picture"]
    n = len(ep)
    valid = np.zeros(n, bool)
    valid[3:] = ep[3:] == ep[:-3]
    idx = np.arange(n)[:, None] + np.arange(-3, 1)[None]
    idx = np.clip(idx, 0, n - 1)
    return pic[idx], valid


if __name__ == "__main__":
    call = sys.argv[1]
    w = dict(np.load("base.npz"))
    t = np.load(f"log/calls/{call}/trace.npz")
    stacks, valid = stacks_of(t)
    feats = []
    with torch.no_grad():
        for s in range(0, len(stacks), 512):
            feats.append(conv_features(w, stacks[s:s + 512]))
    f = torch.cat(feats)
    wcall = dict(np.load(f"log/calls/{call}/weights.npz"))
    h = torch.relu(f @ torch.from_numpy(wcall["7.weight"]).T + torch.from_numpy(wcall["7.bias"])).numpy()
    err = np.abs(h - t["hidden"].astype(np.float32)).max(1)
    print("valid", valid.sum(), "of", len(valid), "max hidden err on valid", err[valid].max(), "on invalid (expected large)", err[~valid].max())
    np.savez_compressed(f"work/feat_{call}.npz", feat=f.numpy().astype(np.float16), valid=valid)
    fa = f.numpy()[valid]
    print("feature stats: mean", fa.mean(), "frac>0", (fa > 0).mean(), "max", fa.max())
