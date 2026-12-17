"""Which hidden units push R+A+B down (vs L+A+B and vs A) near pipe 4?"""
import numpy as np

from common import load, NAMES, SHORT

d = load()
ep, x, q, act, rnd, H, w, rmax, dx = d["ep"], d["x"], d["q"], d["act"], d["rnd"], d["H"], d["w"], d["rmax"], d["dx"]
W9, b9 = w["9.weight"], w["9.bias"]

# states: before clearing pipe 4 (rmax < 905), Mario between x 850 and 900
pre4 = rmax < 905
p4near = pre4 & (x >= 850) & (x <= 900)
p4low = p4near & (q.max(1) < 15)
p4hi = p4near & (q.max(1) >= 15)
edge = pre4 & (x >= 800) & (x < 850) & (q.max(1) < 10) & (rmax >= 850)
p3stuck = (x >= 700) & (x <= 723) & (q.max(1) < 10) & (rmax <= 723)
normal = q.max(1) > 60
print("counts: p4near", p4near.sum(), "p4low", p4low.sum(), "p4hi", p4hi.sum(), "edge(800-850 after reaching 850)", edge.sum(),
      "p3stuck", p3stuck.sum(), "normal", normal.sum())
for nm, m in (("p4near", p4near), ("p4low", p4low), ("p4hi", p4hi), ("edge", edge), ("p3stuck", p3stuck)):
    g = m & ~rnd
    h = np.bincount(act[g], minlength=12)
    print(f"{nm:8s} greedy actions:", {SHORT[i]: int(h[i]) for i in range(12) if h[i]})
    print(f"{nm:8s} mean Q-max: " + " ".join(f"{SHORT[a]}={np.mean(q[m, a] - q[m].max(1)):.2f}" for a in range(12)))


def contrib(m, a, b, k=15):
    dW = W9[a] - W9[b]
    C = H[m] * dW  # (n, 512)
    tot = C.sum(1)
    mc = C.mean(0)
    print(f"\n== Q[{NAMES[a]}]-Q[{NAMES[b]}] on {m.sum()} states: bias {b9[a]-b9[b]:.3f}, hidden mean {tot.mean():.3f} "
          f"(p10 {np.percentile(tot,10):.2f}, p90 {np.percentile(tot,90):.2f})")
    order = np.argsort(mc)
    print("  most negative units: unit meanContrib  fracActive(m) meanAct(m) | fracActive(normal) meanAct(normal) | dW")
    for h in order[:k]:
        print(f"   {h:3d} {mc[h]:8.3f}  {(H[m, h] > 0).mean():.2f} {H[m, h].mean():7.2f} | {(H[normal, h] > 0).mean():.2f} {H[normal, h].mean():7.2f} | {dW[h]: .4f}")
    print("  most positive units:")
    for h in order[::-1][:8]:
        print(f"   {h:3d} {mc[h]:8.3f}  {(H[m, h] > 0).mean():.2f} {H[m, h].mean():7.2f} | {(H[normal, h] > 0).mean():.2f} {H[normal, h].mean():7.2f} | {dW[h]: .4f}")


for m, nm in ((p4low, "p4low"), (p4hi, "p4hi"), (edge, "edge")):
    print("\n########", nm)
    contrib(m, 4, 9)
    contrib(m, 4, 5)
