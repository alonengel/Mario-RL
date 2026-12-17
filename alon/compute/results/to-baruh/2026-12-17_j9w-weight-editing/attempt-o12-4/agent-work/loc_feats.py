"""Is any single conv feature a clean location cue for x 1484..1506 (approach to the goomba pair after pit 2)?"""
import numpy as np

Fs, xs, qs = [], [], []
for c in ["001", "002", "003", "004"]:
    Fs.append(np.load("work/feats_" + c + ".npy"))
    t = np.load("log/calls/" + c + "/trace.npz")
    xs.append(t["x_before"]); qs.append(t["q"].max(1))
F, xb, mq = np.concatenate(Fs), np.concatenate(xs), np.concatenate(qs)
target = (xb >= 1484) & (xb <= 1506)
other = ((xb < 1440) | (xb > 1600))
print("target n=%d other n=%d" % (target.sum(), other.sum()))
p10 = np.percentile(F[target], 10, axis=0)
hi_other = np.percentile(F[other], 99.5, axis=0)
mx_other = F[other].max(0)
sep = p10 - hi_other
order = np.argsort(-sep)[:10]
for j in order:
    print("feat %4d (ch %2d r %d c %d): target p10 %.2f median %.2f | other p99.5 %.2f max %.2f | sep %.2f" % (
        j, j // 49, (j % 49) // 7, j % 7, p10[j], np.median(F[target, j]), hi_other[j], mx_other[j], sep[j]))
