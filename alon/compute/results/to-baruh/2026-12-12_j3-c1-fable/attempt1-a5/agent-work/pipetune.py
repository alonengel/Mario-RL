"""Conv3 channels tuned to pipe position.  python work/pipetune.py CALL [ch ...]
Without channels: rank channels (rows 4..6) by response to a pipe centred in the receptive field.
With channels: tuning table (grid row 6 and 5) vs left edge column of the pipe (frames with exactly one pipe)."""
import sys
import numpy as np
call = sys.argv[1]
chs = [int(v) for v in sys.argv[2:]]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
F4 = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
valid = Fz["valid"]
PL = np.load(f"work/pipe_{call}.npz")["left"]
npipe = (PL >= 0).sum(1)
xb = t["x_before"]
inpipezone = (xb >= 330) & (xb <= 1010)
nopipe = valid & (npipe == 0)
if not chs:
    for r in (6, 5, 4):
        res = []
        for c in range(7):
            lo, hi = 8 * c + 8, 8 * c + 20
            m = valid & ((PL >= lo) & (PL <= hi)).any(1)
            a = F4[m][:, :, r, c].mean(0); b = F4[nopipe][:, :, r, c].mean(0)
            fa = (F4[m][:, :, r, c] > 0.05).mean(0); fb = (F4[nopipe][:, :, r, c] > 0.05).mean(0)
            for ch in range(64):
                res.append((fa[ch] - fb[ch], ch, c, a[ch], b[ch], fa[ch], fb[ch]))
        res.sort(reverse=True)
        print(f"grid row {r}: best (channel, col): mean with pipe / without; frac active with / without")
        seen = {}
        for s, ch, c, a, b, fa, fb in res:
            seen.setdefault(ch, []).append((c, a, b, fa, fb))
        ranked = sorted(seen.items(), key=lambda kv: -np.mean([v[3] - v[4] for v in kv[1]]))[:8]
        for ch, v in ranked:
            print(f"  ch{ch}: " + " ".join(f"c{c}:{a:.2f}/{b:.2f}({fa:.2f}/{fb:.2f})" for c, a, b, fa, fb in sorted(v)))
else:
    one = valid & (npipe == 1) & inpipezone
    left = PL.max(1)
    for ch in chs:
        for r in (6, 5):
            print(f"channel {ch} grid row {r}: mean activation by pipe left edge col (frames with exactly one pipe); last col = frac active on no-pipe frames")
            print("  left   n   " + " ".join(f"  c{c}  " for c in range(7)))
            for l0 in range(0, 74, 3):
                m = one & (left >= l0) & (left < l0 + 3)
                if m.sum() < 3:
                    continue
                print(f"  {l0:2d}-{l0 + 2:2d} {m.sum():4d} " + " ".join(f"{v:6.2f}" for v in F4[m][:, ch, r, :].mean(0)))
            print("  no-pipe frac>0.05: " + " ".join(f"{v:6.2f}" for v in (F4[nopipe][:, ch, r, :] > 0.05).mean(0)))
