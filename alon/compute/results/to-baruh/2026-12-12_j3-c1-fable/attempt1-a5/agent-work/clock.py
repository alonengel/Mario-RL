"""Is there a conv3 feature that follows the 48-frame blink of the HUD coin icon in ALL frames?
python work/clock.py CALL  -> features with the largest share of variance explained by (decision index mod 12)"""
import sys
import numpy as np
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
valid = Fz["valid"]
F = Fz["feat"][valid].astype(np.float32)
ph = (t["step"][valid] % 12).astype(int)
tot = F.var(0) + 1e-6
means = np.stack([F[ph == p].mean(0) for p in range(12)])  # (12, 3136)
between = means.var(0)
r2 = between / tot
order = np.argsort(-r2)[:20]
print("feature            R2    mean by phase 0..11                                         | min over phase of q10, max of q90")
for k in order:
    q10 = [np.quantile(F[ph == p][:, k], 0.1) for p in range(12)]
    q90 = [np.quantile(F[ph == p][:, k], 0.9) for p in range(12)]
    print(f"ch{k // 49}[{k % 49 // 7},{k % 7}]".ljust(12) + f" {r2[k]:.2f}  " + " ".join(f"{v:.2f}" for v in means[:, k])
          + "  | q10: " + " ".join(f"{v:.1f}" for v in q10) + "  q90: " + " ".join(f"{v:.1f}" for v in q90))
