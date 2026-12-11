import numpy as np, sys
w = dict(np.load("base.npz"))
u = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
row = w["7.weight"][u]; b = w["7.bias"][u]
z = np.load("work/feats_000.npz"); Fe = z["F"].astype(np.float32)
mf = Fe.mean(0)
o = np.argsort(row)[::-1]
print(f"unit {u}: bias {b:+.3f}, row norm {np.linalg.norm(row):.2f}, d = {w['9.weight'][1,u]-w['9.weight'][0,u]:+.3f}")
print("largest positive weights (ch,r,c: weight, mean feature):")
print("  " + ", ".join(f"ch{f//49} r{(f%49)//7} c{f%7}: {row[f]:+.2f} ({mf[f]:.2f})" for f in o[:n]))
print("largest negative weights:")
print("  " + ", ".join(f"ch{f//49} r{(f%49)//7} c{f%7}: {row[f]:+.2f} ({mf[f]:.2f})" for f in o[::-1][:n]))
# channel-level summary of positive mass
R = row.reshape(64, 7, 7)
pos = np.clip(R, 0, None).sum((1, 2)); neg = np.clip(R, None, 0).sum((1, 2))
print("channels with most positive mass:", [(int(c), round(float(pos[c]), 2)) for c in np.argsort(pos)[::-1][:8]])
print("channels with most negative mass:", [(int(c), round(float(neg[c]), 2)) for c in np.argsort(neg)[:8]])
