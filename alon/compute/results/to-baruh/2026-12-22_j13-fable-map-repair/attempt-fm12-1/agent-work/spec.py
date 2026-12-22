"""specificity of hidden units for a given set of states: is there a unit that is on there and (almost) nowhere else?"""
import sys; sys.path.insert(0,"work")
from lib import *
def specific(H, target, top=12, label=""):
    other = ~target
    mn = H[target].min(0); mean_t = H[target].mean(0)
    q99 = np.quantile(H[other], 0.99, axis=0); q999 = np.quantile(H[other], 0.999, axis=0)
    frac = (H[other] > 0.5*np.maximum(mn,1e-6)[None,:]).mean(0)       # how often elsewhere it reaches half of its minimum here
    score = np.where(mn > 0.5, frac, 1.0)
    order = np.argsort(score)[:top]
    print(f"{label} units most specific to the {target.sum()} target states:")
    print("unit | min / mean activation in target | elsewhere: frac above half that min, q99, q99.9, max")
    for h in order:
        print(f"{h:4d} | {mn[h]:6.2f} {mean_t[h]:6.2f} | {frac[h]:.4f} {q99[h]:6.2f} {q999[h]:6.2f} {H[other][:,h].max():6.2f}")
    return order
