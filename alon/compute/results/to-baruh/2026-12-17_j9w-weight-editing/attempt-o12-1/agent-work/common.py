import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAMES = ["noop","R","RA","RB","RAB","A","L","LA","LB","LAB","dn","up"]

def load_trace(call="000"):
    t = dict(np.load(f"log/calls/{call}/trace.npz"))
    r = json.load(open(f"log/calls/{call}/result.json"))
    return t, r

def stacks(t, idx):
    """4-frame stacks for trace rows idx (rows must have 3 predecessors in the same episode)."""
    pic, ep = t["picture"], t["episode"]
    out = np.zeros((len(idx), 4, 84, 84), np.uint8)
    ok = np.zeros(len(idx), bool)
    for j, i in enumerate(idx):
        if i >= 3 and ep[i - 3] == ep[i]:
            out[j] = pic[i - 3:i + 1]
            ok[j] = True
    return out, ok

def conv_features(w, x):
    """3136 conv features (input of Linear 7), same ops as mario_tool.forward"""
    import torch, torch.nn.functional as F
    tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}
    with torch.no_grad():
        x = torch.from_numpy(x).float().div_(255.0)
        x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
        x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
        x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
    return x.numpy()

def head(w, feat):
    h = np.maximum(feat @ w["7.weight"].T + w["7.bias"], 0)
    return h @ w["9.weight"].T + w["9.bias"], h
