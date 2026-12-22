"""Units 462, 263, 107, 482 separately: activity at the pit edges vs. everywhere else (calls 6 and 7)."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
J = [2, 4, 5, 7, 9]
rowsT = []
for call in (6, 7):
    t, r = load_trace(call); d = describe_all(t)
    H = t["hidden"]; x = t["x_before"]; Q = t["q"]
    keep = (t["step"] < 450) & (d["mr"] >= 0)
    gr = d["ground"]
    edge = keep & gr & (d["mr"] == 10) & (d["pit_dx"] == 1)
    edge2 = keep & gr & (d["mr"] == 10) & (d["pit_dx"] == 2)
    nopit_g = keep & gr & (d["pit_dx"] > 6)
    nopit_a = keep & ~gr & (d["pit_dx"] > 6)
    overpit_a = keep & ~gr & (d["pit_dx"] <= 2)
    print(f"call {call}: n edge(dx1) {int(edge.sum())}, dx2 {int(edge2.sum())}, ground no pit {int(nopit_g.sum())}, air no pit {int(nopit_a.sum())}, air pit<=2 {int(overpit_a.sum())}")
    for u in (462, 263, 107, 482, 238, 244):
        a = H[:, u]
        print(f"   unit {u}: edge mean {a[edge].mean():5.1f} min {a[edge].min():5.1f} | dx2 mean {a[edge2].mean():5.1f} | ground no pit: P(>2) {np.mean(a[nopit_g] > 2):.3f} mean {a[nopit_g].mean():.2f} | air no pit: P(>2) {np.mean(a[nopit_a] > 2):.3f} mean {a[nopit_a].mean():.2f} | air pit<=2: mean {a[overpit_a].mean():.1f}")
    # jump wish at the edge
    jc = Q[:, [2, 4]].max(1) - np.delete(Q, [2, 4], axis=1).max(1)
    print("   at the edge: (best of R+A, R+A+B) minus best other action: pct 0/10/25/50:", np.percentile(jc[edge], [0, 10, 25, 50]))
    jcA = Q[:, J].max(1) - Q[:, [0, 1, 3, 6, 8, 10, 11]].max(1)
    print("   at the edge: best A-action minus best non-A action: pct 0/10/25/50:", np.percentile(jcA[edge], [0, 10, 25, 50]))
