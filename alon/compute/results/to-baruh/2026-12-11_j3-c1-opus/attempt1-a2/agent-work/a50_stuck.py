import numpy as np
Fs, Hs, B, M, X, DQ = [], [], [], [], [], []
for call in ("002", "003", "004"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; ep = t["episode"]; x = t["x_before"]
    # blocked: x unchanged over the last 3 decisions (so the 4 frames are static)
    blk = (ep[idx] == ep[idx - 3]) & (x[idx] == x[idx - 1]) & (x[idx - 1] == x[idx - 2]) & (x[idx - 2] == x[idx - 3])
    mov = (ep[idx] == ep[idx - 3]) & (x[idx] - x[idx - 3] >= 15)
    Fs.append(z["F"].astype(np.float32)); Hs.append(t["hidden"][idx].astype(np.float32)); B.append(blk); M.append(mov); X.append(x[idx])
    q = t["q"][idx]; DQ.append(q[:, 1] - q[:, 0])
Fe = np.concatenate(Fs); H = np.concatenate(Hs); blk = np.concatenate(B); mov = np.concatenate(M); x = np.concatenate(X); dq = np.concatenate(DQ)
print("blocked", blk.sum(), "moving", mov.sum())
print("blocked x values:", np.unique(x[blk], return_counts=True))
for name, A in (("conv3", Fe), ("hidden", H)):
    mb, mm = A[blk].mean(0), A[mov].mean(0)
    fb, fm = (A[blk] > 0.05).mean(0), (A[mov] > 0.05).mean(0)
    sep = fb - fm
    o = np.argsort(sep)[::-1][:8]
    print(name, "higher when blocked:", [(int(f) if name == "hidden" else f"ch{f//49} r{(f%49)//7} c{f%7}", round(float(fb[f]), 2), round(float(fm[f]), 3), round(float(mb[f]), 2)) for f in o])
