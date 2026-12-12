"""Step 4: undo the step-3 unit; hidden unit 2 becomes 'pipe 2 is still too far to jump at: do not press A'."""
import numpy as np, torch, sys
sys.path.insert(0, ".")
from mario_tool import forward
w = dict(np.load("log/steps/02/network.npz"))      # step 2 network = base + units 0 and 1 (unit 2 still the dead original)
H = 2
def idx(ch, row, col): return ch * 49 + row * 7 + col
w["7.weight"][H, :] = 0.0
w["7.weight"][H, idx(43, 4, 6)] = 1.0    # top of a 3-block pipe (pipe 2 only) at picture columns 58-66
w["7.weight"][H, idx(60, 5, 6)] = 1.0    # a pipe's left edge at columns 62-68
w["7.weight"][H, idx(63, 6, 5)] = 1.0    # a pipe's left edge at columns 64-70
w["7.weight"][H, idx(60, 5, 5)] = -2.0   # the same detector one column nearer (columns 52-60): pipe is in jumping range -> off
w["7.weight"][H, idx(3, 4, 6)] = -3.0    # top of a 4-block pipe (pipes 3 and 4) -> off
w["7.bias"][H] = -0.5
w["9.weight"][0, H] = 0.0
w["9.weight"][1, H] = -3.0
for k in w: assert w[k].dtype == np.float32
np.savez("work/step4.npz", **w)
for call in ("002", "003"):
    t = np.load(f"log/calls/{call}/trace.npz"); valid = np.load(f"work/feats_{call}.npz")["valid"]
    ref = dict(np.load("log/steps/02/network.npz"))
    pic = t["picture"]; n = len(pic)
    st = np.stack([pic[i-3:i+1] if i >= 3 else np.repeat(pic[i:i+1], 4, 0) for i in range(n)])
    def run(ww):
        tw = {k: torch.from_numpy(v) for k, v in ww.items()}
        with torch.no_grad():
            q = torch.cat([forward(tw, torch.from_numpy(st[s:s+1024]))[0] for s in range(0, n, 1024)]).numpy()
        return q[:, 1] - q[:, 0]
    d_new, d_old = run(w), run(ref)
    x = t["x_before"]; ch = (np.abs(d_new - d_old) > 0.05) & valid
    fl = ((d_new > 0) != (d_old > 0)) & valid
    print(f"frames of call {call}: changed vs step-2 network {ch.sum()} of {valid.sum()}; x-hist(50) {dict(zip(*[v.tolist() for v in np.unique(x[ch] // 50 * 50, return_counts=True)]))}; largest drop {(d_new - d_old)[valid].min():.2f}; flips {fl.sum()} (jump->walk {((d_new <= 0) & (d_old > 0) & valid).sum()}) at x {dict(zip(*[v.tolist() for v in np.unique(x[fl] // 50 * 50, return_counts=True)]))}")
