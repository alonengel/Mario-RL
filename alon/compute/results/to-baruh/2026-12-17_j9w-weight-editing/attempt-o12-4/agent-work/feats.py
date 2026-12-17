"""Recompute the 3136 conv features (input of Linear 7) for every decision of a trace.
The 4-picture stack is rebuilt from consecutive pictures of the same episode (the first 3 decisions
of an episode miss older pictures from the random start; they are filled with the oldest available)."""
import sys
import numpy as np
import torch
import torch.nn.functional as F


def conv_features(w, x):
    # same computation as forward() in mario_tool.py, up to the flatten
    x = x.float().div_(255.0)
    x = F.relu(F.conv2d(x, w["0.weight"], w["0.bias"], stride=4))
    x = F.relu(F.conv2d(x, w["2.weight"], w["2.bias"], stride=2))
    return F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)


def stacks(ep):
    n = len(ep)
    idx = np.zeros((n, 4), int)
    for i in range(n):
        for j in range(4):
            k = i - (3 - j)
            while k < i and (k < 0 or ep[k] != ep[i]):
                k += 1
            idx[i, j] = k
    return idx


def main(call):
    t = np.load("log/calls/" + call + "/trace.npz")
    ep, st, pic = t["episode"], t["step"], t["picture"]
    w = {k: torch.from_numpy(v) for k, v in np.load("base.npz").items()}
    idx = stacks(ep)
    torch.set_num_threads(4)
    out = []
    with torch.no_grad():
        for s in range(0, len(ep), 512):
            x = torch.from_numpy(pic[idx[s:s + 512]])
            out.append(conv_features(w, x).numpy())
    Fe = np.concatenate(out).astype(np.float32)
    np.save("work/feats_" + call + ".npy", Fe)
    np.save("work/stackidx_" + call + ".npy", idx)
    h = np.maximum(Fe @ w["7.weight"].numpy().T + w["7.bias"].numpy(), 0)
    Hs = t["hidden"].astype(np.float32)
    full = np.array([(st[i] - st[idx[i, 0]]) == 3 for i in range(len(ep))])
    err = np.abs(h - Hs).max(1)
    print("decisions:", len(ep), " with full history:", int(full.sum()))
    print("max |hidden - stored| (full history): %.4f   median %.5f" % (err[full].max(), np.median(err[full])))
    print("max |hidden - stored| (partial history): %.4f" % err[~full].max())


if __name__ == "__main__":
    main(sys.argv[1])
