import numpy as np, sys
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w = dict(np.load(sys.argv[1]))
A = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
W9 = w["9.weight"]; W7 = w["7.weight"]; b7 = w["7.bias"]
rn = np.linalg.norm(W7, axis=1)
cn = np.linalg.norm(W9, axis=0)
order = np.argsort(-rn)
print("hidden units by 7.weight row norm (top 20):")
for h in order[:20]:
    dev = W9[:, h] - W9[:, h].mean()
    print(f"h={h:3d} rownorm={rn[h]:6.3f} b7={b7[h]: .3f} W9col norm={cn[h]:.3f} mean={W9[:, h].mean(): .3f}  dev:", np.round(dev, 3))
print("\nhidden units by W9 col norm (top 20):")
for h in np.argsort(-cn)[:20]:
    dev = W9[:, h] - W9[:, h].mean()
    print(f"h={h:3d} rownorm={rn[h]:6.3f} b7={b7[h]: .3f} W9col norm={cn[h]:.3f} mean={W9[:, h].mean(): .3f}  dev:", np.round(dev, 3))
# distribution of row norms
print("\nrow norm histogram:", np.histogram(rn, bins=[0, 0.6, 0.65, 0.7, 0.8, 1, 2, 5, 20]))
# per-unit "action-specific" spread: std of W9 column across actions
sp = W9.std(0)
print("W9 column std across actions: median %.4f, max %.4f" % (np.median(sp), sp.max()))
print("top spread units:", np.argsort(-sp)[:20], np.round(np.sort(sp)[::-1][:20], 3))
