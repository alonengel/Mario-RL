import numpy as np, json, sys, torch
sys.path.insert(0, ".")
from mario_tool import forward
np.set_printoptions(linewidth=220, precision=2, suppress=True)
CH = np.array(list(".#eM"))
ACT = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]

def load(call):
    t = dict(np.load(f"log/calls/{call}/trace.npz"))
    r = json.load(open(f"log/calls/{call}/result.json"))
    return t, r

def show(pic):
    return "\n".join("".join(CH[row]) for row in pic)

def show_seq(pics):
    """several pictures side by side"""
    lines = []
    for r in range(13):
        lines.append("  ".join("".join(CH[p[r]]) for p in pics))
    return "\n".join(lines)

def stacks(t):
    """reconstruct (N,4,13,16) stacks from newest pictures; valid[i] False where older frames unknown"""
    pic = t["picture"]; ep = t["episode"]; n = len(ep)
    S = np.zeros((n,4,13,16), np.uint8); valid = np.ones(n, bool)
    for i in range(n):
        for k in range(4):
            j = i-(3-k)
            if j >= 0 and ep[j]==ep[i]:
                S[i,k] = pic[j]
            else:
                valid[i] = False
                # pad with earliest available frame of this episode
                jj = j
                while jj < 0 or ep[jj]!=ep[i]: jj += 1
                S[i,k] = pic[jj]
    return S, valid

def run(w, S, bs=4096):
    tw = {k: torch.from_numpy(v) for k,v in w.items()}
    qs, hs = [], []
    with torch.no_grad():
        for i in range(0, len(S), bs):
            q,h = forward(tw, torch.from_numpy(S[i:i+bs]))
            qs.append(q.numpy()); hs.append(h.numpy())
    return np.concatenate(qs), np.concatenate(hs)

def feats(w, S, bs=4096):
    """conv3 output (N,64,7,8)"""
    import torch.nn.functional as F
    tw = {k: torch.from_numpy(v) for k,v in w.items()}
    out = []
    with torch.no_grad():
        for i in range(0, len(S), bs):
            x = torch.from_numpy(S[i:i+bs])
            x = (x.unsqueeze(2) == torch.arange(4, dtype=x.dtype).view(1, 1, -1, 1, 1)).float().flatten(1, 2)
            x = F.relu(F.conv2d(x, tw["1.weight"], tw["1.bias"], padding=1))
            x = F.relu(F.conv2d(x, tw["3.weight"], tw["3.bias"], stride=2, padding=1))
            out.append(x.numpy())
    return np.concatenate(out)

def mario_pos(pic):
    rc = np.argwhere(pic==3)
    if len(rc)==0: return None
    return tuple(rc[-1])  # lowest cell
