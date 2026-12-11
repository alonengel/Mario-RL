"""Helpers for offline analysis of traces (no game playing)."""
import json, sys, numpy as np, torch
sys.path.insert(0, ".")
from mario_tool import forward

def load_call(call):
    t = np.load(f"log/calls/{call}/trace.npz")
    d = {k: t[k] for k in t.files}
    d["res"] = json.load(open(f"log/calls/{call}/result.json"))
    return d

def stacks(t, idx):
    """Rebuild the (4,84,84) input for trace rows idx (rows whose 3 predecessors are the same episode)."""
    ep, pic = t["episode"], t["picture"]
    out, ok = [], []
    for i in idx:
        if i >= 3 and ep[i-3] == ep[i]:
            out.append(pic[i-3:i+1]); ok.append(i)
    return np.stack(out), np.array(ok)

def conv_features(w, x):
    """uint8 (B,4,84,84) -> flattened conv features (B,3136)"""
    import torch.nn.functional as F
    tw = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
    x = torch.from_numpy(x.copy()).float().div_(255.0)
    with torch.no_grad():
        for i, stride in ((0, 4), (2, 2)):
            x = F.relu(F.conv2d(F.pixel_unshuffle(x, stride), tw[f"{i}.conv.weight"], tw[f"{i}.conv.bias"]))
        x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
    return x.numpy()

def run(w, x):
    tw = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
    with torch.no_grad():
        q, h = forward(tw, torch.from_numpy(x.copy()))
    return q.numpy(), h.numpy()

def montage(pics, labels, path, ncol=8, scale=3):
    from PIL import Image, ImageDraw
    n = len(pics); nrow = (n + ncol - 1)//ncol
    W = 84*scale; H = 84*scale + 12
    im = Image.new("L", (ncol*W, nrow*H), 0)
    dr = ImageDraw.Draw(im)
    for k, (p, l) in enumerate(zip(pics, labels)):
        r, c = divmod(k, ncol)
        im.paste(Image.fromarray(p).resize((W, 84*scale), Image.NEAREST), (c*W, r*H+12))
        dr.text((c*W+2, r*H), l, fill=255)
    im.save(path)
