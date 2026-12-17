"""Proposed W9 column for the detector (unit 3) and its offline effect, on top of the step-1 network (work/try1.npz).
Column: +c on the twins (1, 3, 0, 6, 8) and -c on the A-actions (2, 4, 5, 7, 9), 0 elsewhere. c = 4.0 / (2 * h_med),
h_med = median activation over FIRING HIGH-regime DOWN rows of call 000 (0.518): a median firing DOWN row then loses 4.0
of A-advantage (= p75 of the HIGH DOWN A-advantage, round 1), so most firing DOWN rows release A.
Call 000: exact float32 hidden (low-regime/hidden_exact.npz; W7 of try1 == base), Q under try1 W9/b9, plus the new unit
from exact conv features. Call 001: exact forward with try1 (common.run_forward), plus the new unit.
Counts greedy (argmax) A-choices flipped to the twin by phase, and every non-twin argmax change.
Saves det_w9col.npy, cand_det.npz (try1 + unit 3), s17_w9_eval.txt, flips_001.npz."""
import sys

import numpy as np

from auclib import HAS_A, NAMES, OUT, ROOT, TWIN, auc, load0, load_trace, load_weights  # noqa: F401

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import conv_features, run_forward  # noqa: E402

U = 3
lines = []


def P(s=""):
    lines.append(s)
    print(s)


w7row = np.load(OUT / "det_w7row.npy")
b7 = float(np.load(OUT / "det_b7.npy"))
d, t0 = load0()
act0 = np.load(OUT / "det_act_000.npz")
z0 = act0["z"]
h3_0 = np.maximum(z0, 0)
HIGH = d["qmax"] > 20
hmed = float(np.median(h3_0[HIGH & (d["phase"] == 2) & (h3_0 > 0)]))
c = 4.0 / (2 * hmed)
col = np.zeros(12, np.float32)
for a, tw in TWIN.items():
    col[a] = -c
    col[tw] = +c
np.save(OUT / "det_w9col.npy", col)
P(f"h_med (firing HIGH DOWN rows) = {hmed:.3f} -> c = {c:.3f}; column = {np.round(col, 3).tolist()}")

w1 = load_weights(ROOT / "work/try1.npz")
cand = {k: v.copy() for k, v in w1.items()}
cand["7.weight"][U] = w7row.astype(np.float32)
cand["7.bias"][U] = np.float32(b7)
cand["9.weight"][:, U] = col
base = load_weights(ROOT / "base.npz")
for k in base:
    assert cand[k].dtype == np.float32 and cand[k].shape == base[k].shape
np.savez(OUT / "cand_det.npz", **cand)
dl2 = {k: float(np.sqrt(((cand[k].astype(np.float64) - w1[k]) ** 2).sum())) for k in ("7.weight", "7.bias", "9.weight")}
P(f"cand_det.npz = try1 + unit {U}: changed entries vs try1: 7.weight {(cand['7.weight'] != w1['7.weight']).sum()}, "
  f"7.bias {(cand['7.bias'] != w1['7.bias']).sum()}, 9.weight {(cand['9.weight'] != w1['9.weight']).sum()}; L2 {dl2}")


def summarize(q_old, q_new, h3, phase=None, land=None, qmax=None, asc=None, label=""):
    a_old, a_new = q_old.argmax(1), q_new.argmax(1)
    isA = HAS_A[a_old]
    twin_of = np.array([TWIN.get(int(a), -1) for a in a_old])
    flip = isA & (a_new == twin_of)
    other = (a_new != a_old) & ~flip
    P(f"\n[{label}] rows {len(a_old)}, unit fires in {(h3 > 0).sum()}; argmax changes {int((a_new != a_old).sum())}: "
      f"A->twin {int(flip.sum())}, other {int(other.sum())}")
    if phase is not None:
        for rname, rm in (("HIGH", qmax > 20), ("LOW", qmax <= 20)):
            s = []
            for pname, g in (("DOWN", phase == 2), ("LAND", land & (phase == 2)), ("UP", phase == 1),
                             ("UP asc1-4", (phase == 1) & (asc >= 1) & (asc <= 4)), ("GROUND", phase == 0)):
                sel = rm & g & isA
                s.append(f"{pname} {int(flip[sel].sum())}/{int(sel.sum())}")
            P(f"   A-choices flipped to twin, {rname}: " + ", ".join(s))
    if other.any():
        P("   non-twin changes:")
        for j in np.flatnonzero(other)[:20]:
            P(f"     row {j}: {NAMES[a_old[j]]} -> {NAMES[a_new[j]]}  h3 {h3[j]:.2f}  old gap "
              f"{q_old[j, a_old[j]] - q_old[j, a_new[j]]:.3f}" + (f" phase {'GUDA?'[phase[j]]}" if phase is not None else ""))
    return a_old, a_new, flip, other


# ---- call 000
z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
assert (z["rows"] == d["rows"]).all()
hx = z["h"].astype(np.float64)
assert np.abs(hx[:, U]).max() == 0
W9t, b9t = w1["9.weight"].astype(np.float64), w1["9.bias"].astype(np.float64)
q_old0 = hx @ W9t.T + b9t
q_new0 = q_old0 + h3_0[:, None] * col[None].astype(np.float64)
asc = np.load(OUT / "phase_index.npz")["asc"]
a_old0, a_new0, flip0, other0 = summarize(q_old0, q_new0, h3_0, d["phase"], d["land"], d["qmax"], asc, "call 000, try1 + unit 3")
for j in np.flatnonzero(flip0 | other0)[:60]:
    P(f"     ep {d['ep'][j]:2d} step {d['step'][j]:4d} x {d['x'][j]:4d} ph {'GUDA?'[d['phase'][j]]} feet {d['y'][j]:.0f} m {d['m'][j]:3d} "
      f"{NAMES[a_old0[j]]:6s}->{NAMES[a_new0[j]]:6s} h3 {h3_0[j]:.2f} Qmax {d['qmax'][j]:.1f}")

# ---- call 001
t1, _ = load_trace(1)
rows1, q1, hid1 = run_forward(w1, t1)
P(f"\ncall 001 exact forward with try1: max |Q - recorded| {np.abs(q1 - t1['q'][rows1]).max():.2e}, argmax agreement "
  f"{(q1.argmax(1) == t1['q'][rows1].argmax(1)).mean():.4f}; unit {U} max {hid1[:, U].max():.3f}")
r1x, F1 = conv_features(t1)
assert (r1x == rows1).all()
h3_1 = np.maximum(F1 @ w7row + b7, 0)
q_new1 = q1.astype(np.float64) + h3_1[:, None] * col[None].astype(np.float64)
a_old1, a_new1, flip1, other1 = summarize(q1.astype(np.float64), q_new1, h3_1, label="call 001, try1 + unit 3")
np.savez(OUT / "flips_001.npz", rows=rows1, h3=h3_1, a_old=a_old1, a_new=a_new1, flip=flip1, other=other1)
ep1, x1, st1 = t1["episode"][rows1], t1["x_before"][rows1], t1["step"][rows1]
for j in np.flatnonzero(flip1 | other1):
    P(f"     ep {ep1[j]:2d} step {st1[j]:4d} x {x1[j]:4d} {NAMES[a_old1[j]]:6s}->{NAMES[a_new1[j]]:6s} h3 {h3_1[j]:.2f} "
      f"Qmax {q1[j].max():.1f}")
(OUT / "s17_w9_eval.txt").write_text("\n".join(lines), encoding="utf-8")
