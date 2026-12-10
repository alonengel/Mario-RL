"""Rebuild the network inputs of a recorded call from its pictures and compute the frozen conv features.

The input of a decision is the newest picture of this decision and of the 3 decisions before it
(same episode). The first 3 decisions of an episode cannot be rebuilt and are marked invalid.
Saves work/feat_CALL.npz: feat (N, 3136) float16 (after ReLU, = input of Linear 7), valid (N,).
Also checks that the rebuilt inputs reproduce the recorded Q values.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from mario_tool import forward  # noqa: E402  (the exact computation; not used to play)


def conv_features(tw, x):
    x = x.float().div(255.0)
    for i, stride in ((0, 4), (2, 2)):
        x = F.relu(F.conv2d(F.pixel_unshuffle(x, stride), tw[f"{i}.conv.weight"], tw[f"{i}.conv.bias"]))
    return F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)


def stacks(t):
    ep, pics = t["episode"], t["picture"]
    n = len(ep)
    valid = np.zeros(n, bool)
    valid[3:] = (ep[3:] == ep[:-3])
    idx = np.arange(n)[:, None] + np.arange(-3, 1)[None, :]
    idx = np.clip(idx, 0, n - 1)
    return pics[idx], valid  # (N, 4, 84, 84) uint8


def main(call):
    w = dict(np.load("base.npz"))
    tw = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
    t = np.load(f"log/calls/{call:03d}/trace.npz")
    X, valid = stacks(t)
    feats, qs = [], []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i:i + 512])
            feats.append(conv_features(tw, xb).numpy().astype(np.float16))
            qs.append(forward(tw, xb)[0].numpy())
    feat, q = np.concatenate(feats), np.concatenate(qs)
    err = np.abs(q - t["q"])[valid].max() if call == 0 else float("nan")
    print("rows", len(valid), "valid", int(valid.sum()), "max |Q rebuilt - Q recorded| (only meaningful for the base network): %.5f" % err)
    np.savez_compressed(f"work/feat_{call:03d}.npz", feat=feat, valid=valid)


if __name__ == "__main__":
    main(int(sys.argv[1]))
