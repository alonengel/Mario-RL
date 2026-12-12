"""Conv3 channels tuned to ground-level goombas.  python work/goombatune.py CALL [ch ...]
Without channels: rank channels at grid rows 6 and 5.  With channels: tuning (row 6 and 5) vs goomba left column."""
import sys
import numpy as np
call = sys.argv[1]
chs = [int(v) for v in sys.argv[2:]]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
F4 = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
valid = Fz["valid"]
G = np.load(f"work/goomba_{call}.npz")["col"]
ng = (G >= 0).sum(1)
none = valid & (ng == 0)
if not chs:
    for r in (6, 5):
        rows = []
        for ch in range(64):
            d = []
            for c in range(1, 7):
                lo, hi = 8 * c + 10, 8 * c + 20  # goomba (7 wide) roughly centred in the RF
                m = valid & ((G >= lo) & (G <= hi)).any(1)
                fa = (F4[m][:, ch, r, c] > 0.05).mean(); fb = (F4[none][:, ch, r, c] > 0.05).mean()
                a = F4[m][:, ch, r, c].mean()
                d.append((fa, fb, a))
            rows.append((np.mean([x[0] - x[1] for x in d]), ch, d))
        rows.sort(reverse=True)
        print(f"grid row {r}: channel: per col 1..6  frac active with goomba in field / without any goomba (mean act)")
        for s, ch, d in rows[:10]:
            print(f"  ch{ch:2d} score {s:.2f}: " + " ".join(f"{fa:.2f}/{fb:.2f}({a:.2f})" for fa, fb, a in d))
else:
    one = valid & (ng >= 1)
    for ch in chs:
        for r in (6, 5):
            print(f"channel {ch} grid row {r}: mean activation by column of the LEFTMOST goomba; frac active on no-goomba frames last")
            print("  gcol    n   " + " ".join(f"  c{c}  " for c in range(7)))
            g = np.where(G >= 0, G, 999).min(1)
            for l0 in range(30, 78, 3):
                m = one & (g >= l0) & (g < l0 + 3)
                if m.sum() < 3:
                    continue
                print(f"  {l0:2d}-{l0 + 2:2d} {m.sum():4d} " + " ".join(f"{v:6.2f}" for v in F4[m][:, ch, r, :].mean(0)))
            print("  no-goomba frac>0.05: " + " ".join(f"{v:6.2f}" for v in (F4[none][:, ch, r, :] > 0.05).mean(0)))
