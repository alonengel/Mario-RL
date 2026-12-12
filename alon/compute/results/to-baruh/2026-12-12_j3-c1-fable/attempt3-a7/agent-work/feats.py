"""Compute conv3 features (flattened 3136) for every trace row of a call, using reconstructed 4-frame stacks.
Saves work/feats_CALL.npz with feats (float16), valid mask (stack fully known), and labels from the Mario locator."""
import sys, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "work")
from mario_pos import mario_rc
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz")
w = {k: torch.from_numpy(v) for k, v in np.load(f"log/calls/{call:03d}/weights.npz").items()}
ep, st, pic = t["episode"], t["step"], t["picture"]
N = len(ep)
stacks = np.zeros((N, 4, 84, 84), np.uint8); valid = np.zeros(N, bool)
for i in range(N):
    if i >= 3 and ep[i-3] == ep[i]:
        stacks[i] = pic[i-3:i+1]; valid[i] = True
    else:
        j0 = i
        while j0 > 0 and ep[j0-1] == ep[i]: j0 -= 1
        idx = [max(j, j0) for j in range(i-3, i+1)]
        stacks[i] = pic[idx]
feats = np.zeros((N, 3136), np.float16); hid = np.zeros((N, 512), np.float32); qs = np.zeros((N, 2), np.float32)
with torch.no_grad():
    for a in range(0, N, 512):
        x = torch.from_numpy(stacks[a:a+512]).float().div_(255.0)
        x = F.relu(F.conv2d(F.pixel_unshuffle(x, 4), w["0.conv.weight"], w["0.conv.bias"]))
        x = F.relu(F.conv2d(F.pixel_unshuffle(x, 2), w["2.conv.weight"], w["2.conv.bias"]))
        x = F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)
        h = F.relu(F.linear(x, w["7.weight"], w["7.bias"]))
        q = F.linear(h, w["9.weight"], w["9.bias"])
        feats[a:a+512] = x.numpy(); hid[a:a+512] = h.numpy(); qs[a:a+512] = q.numpy()
err = np.abs(qs - t["q"])[valid].max(); errh = np.abs(hid - t["hidden"].astype(np.float32))[valid].max()
print("N", N, "valid", valid.sum(), "max q err", err, "max hidden err", errh)
rc = np.array([mario_rc(p) for p in pic])
np.savez_compressed(f"work/feats_{call:03d}.npz", feats=feats, valid=valid, mrow=rc[:,0], mcol=rc[:,1])
