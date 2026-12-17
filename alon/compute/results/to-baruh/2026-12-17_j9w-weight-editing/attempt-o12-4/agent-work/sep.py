import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
maxq = q.max(1)
hasA = np.isin(act, [2, 4, 5, 7, 9])
stuck = maxq < 5
release = (~hasA) & (maxq >= 20) & ~rnd      # greedy non-A decisions in decent states
normal = maxq >= 50
print("unit | stuck p1 p5 p50 | release p50 p95 p99 max | normal p99 max")
for u in [322, 349, 432, 379, 367, 137, 463, 244, 148]:
    a = H[:, u]
    print(f"{u:4d} | {np.percentile(a[stuck],1):5.1f} {np.percentile(a[stuck],5):5.1f} {np.percentile(a[stuck],50):5.1f} | "
          f"{np.percentile(a[release],50):5.1f} {np.percentile(a[release],95):5.1f} {np.percentile(a[release],99):5.1f} {a[release].max():5.1f} | "
          f"{np.percentile(a[normal],99):5.1f} {a[normal].max():5.1f}")
# combos
for combo in [(349, 367), (349, 432, 367), (322, 349, 432, 379, 367)]:
    a = H[:, list(combo)].sum(1)
    print(combo, f"stuck p1 {np.percentile(a[stuck],1):.1f} p5 {np.percentile(a[stuck],5):.1f} | release p95 {np.percentile(a[release],95):.1f} p99 {np.percentile(a[release],99):.1f} max {a[release].max():.1f} | normal p99 {np.percentile(a[normal],99):.1f}")
