import numpy as np
# pool both calls' recorded states near pit 1 edge: air (rising/high) vs ground
rows = []
for call in ("000", "001"):
    t = dict(np.load(f"log/calls/{call}/trace.npz"))
    if call == "001":
        import subprocess
    z = np.load(f"work/feats_{call}.npz") if __import__("os").path.exists(f"work/feats_{call}.npz") else None
    if z is None: continue
    idx = z["idx"]; Fe = z["F"].astype(np.float32)
    x = t["x_before"][idx]; feet = np.load(f"work/feet_{call}.npy")[idx]
    rows.append((Fe, x, feet))
Fe = np.concatenate([r[0] for r in rows]); x = np.concatenate([r[1] for r in rows]); feet = np.concatenate([r[2] for r in rows])
air = (feet <= 63) & (x >= 1055) & (x <= 1100)
gnd = (feet >= 69) & (x >= 1050) & (x <= 1100)
print("air", air.sum(), "gnd", gnd.sum())
ma, mg = Fe[air].mean(0), Fe[gnd].mean(0)
sa, sg = Fe[air].std(0), Fe[gnd].std(0)
sep = (ma - mg) / np.sqrt(0.5 * (sa**2 + sg**2) + 1e-3)
o = np.argsort(sep)[::-1]
print("higher in air near edge:")
for f in o[:12]:
    print(f"  ch{f//49:2d} r{(f%49)//7} c{f%7}: sep {sep[f]:+.2f} air {ma[f]:.2f} gnd {mg[f]:.2f} | frac>0 air {np.mean(Fe[air][:,f]>0):.2f} gnd {np.mean(Fe[gnd][:,f]>0):.2f}")
print("higher on ground near edge:")
for f in o[::-1][:12]:
    print(f"  ch{f//49:2d} r{(f%49)//7} c{f%7}: sep {sep[f]:+.2f} air {ma[f]:.2f} gnd {mg[f]:.2f} | frac>0 air {np.mean(Fe[air][:,f]>0):.2f} gnd {np.mean(Fe[gnd][:,f]>0):.2f}")
