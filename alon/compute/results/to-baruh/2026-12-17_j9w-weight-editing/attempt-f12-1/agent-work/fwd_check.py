# End-to-end check of an edited network on recorded stacks, using forward() of mario_tool (no game is played).
import numpy as np, torch, sys, json
sys.path.insert(0, ".")
from mario_tool import forward
net_file, call = sys.argv[1], sys.argv[2]
w = {k: torch.from_numpy(v) for k, v in np.load(net_file).items()}
t = np.load("log/calls/%s/trace.npz" % call)
ep, st, x, a, pic = t["episode"], t["step"], t["x_before"], t["action"], t["picture"]
N = len(ep); idx = np.arange(N)
valid = np.zeros(N, bool); valid[3:] = ep[3:] == ep[:-3]
anew = np.full(N, -1)
with torch.no_grad():
    for s in range(0, N, 2048):
        ii = np.flatnonzero(valid[s:s+2048]) + s
        if len(ii) == 0: continue
        stack = torch.from_numpy(pic[np.stack([ii-3, ii-2, ii-1, ii], 1)])
        q, h = forward(w, stack)
        anew[ii] = q.argmax(1).numpy()
np.save("work/anew_%s.npy" % call, anew)
ch = valid & (anew != a) & ~t["random"]
print("recorded (non-random) decisions whose argmax changes:", int(ch.sum()), "of", int((valid & ~t["random"]).sum()), "| by x-bin(100):", dict(zip(*np.unique(x[ch]//100*100, return_counts=True))))
res = json.load(open("log/calls/%s/result.json" % call))["episodes"]
for E in [int(v) for v in sys.argv[3:]]:
    m = np.flatnonzero((ep == E) & valid)[-10:]
    print("ep%2d x %s | recorded %s | edited net %s" % (E, x[m], a[m], anew[m]))
