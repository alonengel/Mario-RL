"""Check with the tool's forward() (exact computation) that a saved network gives the actions I designed."""
import sys, numpy as np, torch
sys.path.insert(0, "work"); sys.path.insert(0, ".")
from util import *
from mario_tool import forward
from netbuild import run_code
path = sys.argv[1]
w = dict(np.load(path))
t = load_trace(0)
ep = t["episode"]
idx = [i for i in range(3, len(ep)) if ep[i] == ep[i - 3]]
stacks = np.stack([t["picture"][i - 3:i + 1] for i in idx])
with torch.no_grad():
    q, hid = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(stacks))
q, hid = q.numpy(), hid.numpy()
code_rec = t["hidden"][idx, :32]
print("stacks", len(idx), "| max |code(forward) - code(recorded)|:", float(np.abs(hid[:, :32] - code_rec).max()))
q2, _ = run_code(w, code_rec)
print("actions equal to my numpy version:", int((q.argmax(1) == q2.argmax(1)).sum()), "of", len(idx), "| max |q diff|", float(np.abs(q - q2).max()))
print("actions:", np.bincount(q.argmax(1), minlength=12))
for k in ("1.weight", "1.bias", "3.weight", "3.bias", "5.weight", "5.bias"):
    print(k, w[k].dtype, w[k].shape, "nonzero", int((w[k] != 0).sum()), "max abs", float(np.abs(w[k]).max()))
