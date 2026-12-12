import numpy as np, torch, sys
sys.path.insert(0, "."); sys.path.insert(0, "work")
from mario_tool import forward
from goomba_det import goomba_cols
t = np.load("log/calls/002/trace.npz"); valid = np.load("work/feats_002.npz")["valid"]
pic = t["picture"]; n = len(pic); x = t["x_before"]; ep = t["episode"]
st = np.stack([pic[i-3:i+1] if i >= 3 else np.repeat(pic[i:i+1], 4, 0) for i in range(n)])
def run(path):
    tw = {k: torch.from_numpy(v) for k, v in np.load(path).items()}
    with torch.no_grad():
        q = torch.cat([forward(tw, torch.from_numpy(st[s:s+1024]))[0] for s in range(0, n, 1024)]).numpy()
    return q[:, 1] - q[:, 0]
d_new, d_old = run("work/step4.npz"), run("log/steps/02/network.npz")
fl = np.flatnonzero(((d_new > 0) != (d_old > 0)) & valid & ((x < 495) | (x > 545)))
for i in fl:
    print(f"ep{ep[i]} x{x[i]} dq {d_old[i]:+.2f} -> {d_new[i]:+.2f} goombas {goomba_cols(pic[i])}")
ch = np.flatnonzero((np.abs(d_new - d_old) > 0.05) & valid & (x > 2000))
print("stairs frames changed:", [(int(ep[i]), int(x[i]), round(float(d_old[i]), 1), round(float(d_new[i]), 1)) for i in ch][:40])
