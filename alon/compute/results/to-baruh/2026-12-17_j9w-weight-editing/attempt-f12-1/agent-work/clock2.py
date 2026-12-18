import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
t = np.load("log/calls/000/trace.npz")
z = np.load("work/feat_000.npz"); feats = z["feats"]; valid = z["valid"]
phase = np.load("work/phase_000.npy")
N = len(phase); F = feats.reshape(N,64,7,7)
ok = valid & (phase>=0)
x = t["x_before"]
def show(name, f):
    f = f.astype(np.float32)
    d = ok & ((phase==2)|(phase==3)); m = ok & np.isin(phase,[0,1,4,5]); b = ok & (phase>=6)
    pc = [0,1,5,50,95,99,100]
    print(name)
    print("   dark  ", np.percentile(f[d],pc))
    print("   mid   ", np.percentile(f[m],pc))
    print("   bright", np.percentile(f[b],pc))
cands = [(4,0,1),(24,0,2),(4,0,0),(48,0,1),(38,0,1),(24,0,1),(24,0,0),(53,0,0),(2,0,0),(51,0,2)]
for ch,r,c in cands:
    show("ch%d r%d c%d"%(ch,r,c), F[:,ch,r,c])
g = lambda ch,r,c: F[:,ch,r,c].astype(np.float32)
show("A = ch4r0c1 - ch48r0c1", g(4,0,1)-g(48,0,1))
show("B = ch4r0c1 + ch24r0c2 - ch48r0c1 - ch24r0c0", g(4,0,1)+g(24,0,2)-g(48,0,1)-g(24,0,0))
show("C = ch4r0c1 + ch38r0c1 - 2*ch48r0c1", g(4,0,1)+g(38,0,1)-2*g(48,0,1))
