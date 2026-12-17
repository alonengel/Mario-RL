"""Two details for the report (statistics only): (1) of U3's firing rows among settled ground rows where try1 picks an
A-action with A held (call 001), how many are within 6 px of a tall-pipe face; (2) every call-001 row that follows a
random L / L+B on the ground near a pipe-3 / pipe-4 face, with the policy action there."""
import numpy as np
from syn2 import HERE, HAS_A, SHORT, load
from s2_detectors import cats

d = load(1)
C, uk, same_prev = cats(d)
z3 = np.load(HERE / "s2_U3_c1.npz")["z"]
s = C["G3p"] & HAS_A[d["a_ref"]] & d["prevA"] & (z3 > 0)
lines = [f"U3 firing on settled A-held A-choice ground rows: {int(s.sum())}; within 6 px of 594/722/898: "
         f"{int((s & d['atbase']).sum())}; zones: " + str({z: int((s & (d['zone'] == z)).sum()) for z in np.unique(d['zone'][s])})]
prev_rnd = np.r_[False, d["rnd"][:-1]] & same_prev
near = ((d["x"] >= 712) & (d["x"] <= 724)) | ((d["x"] >= 888) & (d["x"] <= 900))
m = near & prev_rnd & np.isin(d["prev"], [6, 8]) & (d["ph"] == 0)
for j in np.flatnonzero(m):
    lines.append(f"  after random {SHORT[d['prev'][j]]}: ep {d['ep'][j]} pos {d['pos'][j]} x {d['x'][j]} -> policy "
                 f"{SHORT[d['a_ref'][j]]}{' (press)' if HAS_A[d['a_ref'][j]] else ''}")
txt = "\n".join(lines)
print(txt)
(HERE / "s14_detail.txt").write_text(txt, encoding="utf-8")
