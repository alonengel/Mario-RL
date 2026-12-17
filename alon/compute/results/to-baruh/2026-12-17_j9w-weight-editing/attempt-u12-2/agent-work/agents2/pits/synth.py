"""Synthetic pit probe: paint a pit (sky in picture rows 72..83) into real 4-frame stacks recorded on flat ground
(level start, x 60-200, where no pit exists), at screen column p in the newest frame, moving with the camera
(older frames: p + k*shift). Measures the change of every conv feature vs p, for Mario on the ground.
Saves synth_curves.npz: p values, mean feature (N_p x 3136) with pit, and without pit."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from common import ROOT, trace

HERE = Path(__file__).resolve().parent
with np.load(ROOT / "base.npz") as z:
    W = {k: torch.from_numpy(z[k].copy()) for k in ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias")}


def conv_feats(x):
    x = x.float().div_(255.0)
    x = Fn.relu(Fn.conv2d(x, W["0.weight"], W["0.bias"], stride=4))
    x = Fn.relu(Fn.conv2d(x, W["2.weight"], W["2.bias"], stride=2))
    x = Fn.relu(Fn.conv2d(x, W["4.weight"], W["4.bias"])).flatten(1)
    return x


def paint(stack, p, shift, width):
    s = stack.copy()
    for k in range(4):  # k=0 oldest
        q = p + (3 - k) * shift
        c0 = int(np.floor(q))
        c1 = int(np.ceil(q + width))
        c0, c1 = max(c0, 0), min(c1, 84)
        if c0 < c1:
            s[k, 72:84, c0:c1] = 137
    return s


if __name__ == "__main__":
    t = trace(2)
    c = np.load(ROOT / "work" / "cache" / "feat002.npz")
    idx, exact = c["idx"], c["exact"]
    x = t["x_before"]
    pic = t["picture"]
    # base states: x 60-200, running right at >= 8 px/decision for the last 3 decisions (camera scrolling)
    cand = []
    for i in np.flatnonzero(exact & (x >= 60) & (x <= 200)):
        j = idx[i]
        dx = np.diff(x[j])
        if (dx >= 8).all() and t["episode"][j[0]] == t["episode"][i]:
            cand.append(i)
    cand = cand[::3][:60]
    print("base stacks:", len(cand))
    P = np.arange(10, 85, 1.0)
    res = {}
    for width in (10.5, 15.75):
        out = np.zeros((len(P), 3136))
        base = None
        with torch.no_grad():
            stacks = np.stack([pic[idx[i]] for i in cand])
            base = conv_feats(torch.from_numpy(stacks)).numpy().mean(0)
            for k, p in enumerate(P):
                ss = []
                for n, i in enumerate(cand):
                    shift = np.clip(np.diff(x[idx[i]]).mean(), 0, 12) / (256 / 84)
                    ss.append(paint(stacks[n], p, shift, width))
                out[k] = conv_feats(torch.from_numpy(np.stack(ss))).numpy().mean(0)
        res[f"w{width}"] = out
        res["base"] = base
    np.savez(HERE / "synth_curves.npz", P=P, base=res["base"], pit1=res["w10.5"], pit2=res["w15.75"])
    print("saved")
