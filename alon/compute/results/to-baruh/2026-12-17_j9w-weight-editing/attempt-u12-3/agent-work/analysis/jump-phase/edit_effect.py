"""Step 5: offline effect of the requested hand-specified edit, for the best available (weak) detector candidates:
    for detector units u: W9[twin, u] += c and W9[A-variant, u] -= c for the pairs (1,2) (3,4) (0,5) (6,7) (8,9).
c = 1 / (median detector activation over HIGH-regime DOWN rows), so that in a typical DOWN row the twins gain +1 and the
A-variants lose 1 (the detector units are silent in the LOW regime, so the high-regime median is the typical value
whenever the edit acts). Only 9.weight changes, so new Q = recorded Q + dW9 @ recorded hidden (checked below).
Also an ORACLE reference (not a network edit): the same +-1 shift applied to exactly the DOWN-labelled rows.
Reports argmax changes per phase and regime (policy decisions; random decisions are unaffected in the game).
Writes edit_effect.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, ROOT, load_trace, load_weights  # noqa: E402

OUT = Path(__file__).resolve().parent
PAIRS = [(1, 2), (3, 4), (0, 5), (6, 7), (8, 9)]  # (twin without A, A-variant)
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
ph, valid, land = lab["phase"], lab["valid"], lab["land"]
w = load_weights(ROOT / "base.npz")
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
h = t["hidden"].astype(np.float64)
q = t["q"].astype(np.float64)
rnd = t["random"]
qmax = q.max(1)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


q_re = h @ W9.T + b9
P(f"check: recomputed Q from recorded hidden: max |dQ| {np.abs(q_re - q).max():.4f}, "
  f"argmax agreement {np.mean(q_re.argmax(1) == q.argmax(1)):.5f}")
q0 = q_re
a0 = q0.argmax(1)


def report(name, qn):
    a1 = qn.argmax(1)
    P(f"--- {name}")
    for rname, rm in (("HIGH Qmax>20", qmax > 20), ("LOW Qmax<=20", qmax <= 20)):
        for pname, pm in (("DOWN", ph == 2), ("LAND", land), ("UP", ph == 1), ("GROUND", ph == 0)):
            m = valid & rm & pm & ~rnd
            if not m.any():
                continue
            ch = m & (a1 != a0)
            a_to_twin = m & HAS_A[a0] & ~HAS_A[a1]
            twin_to_a = m & ~HAS_A[a0] & HAS_A[a1]
            nA = (m & HAS_A[a0]).sum()
            P(f"  {rname:13s} {pname:6s} n={m.sum():5d}  argmax changed {ch.sum():4d} ({ch.sum() / m.sum():.2f});"
              f"  A->noA {a_to_twin.sum():4d} of {nA:4d} A-choices ({a_to_twin.sum() / max(nA, 1):.2f});  noA->A {twin_to_a.sum()}")
    m = valid & ~rnd & (a1 != a0)
    if m.any():
        pairs, cnt = np.unique(np.stack([a0[m], a1[m]], 1), axis=0, return_counts=True)
        o = np.argsort(-cnt)[:8]
        P("  most common changes: " + ", ".join(f"{NAMES[pairs[k][0]]}->{NAMES[pairs[k][1]]}:{cnt[k]}" for k in o))


for name, units in (("unit 89", [89]), ("units 89+181+153+70", [89, 181, 153, 70])):
    s = h[:, units].sum(1)
    medD = np.median(s[valid & (qmax > 20) & (ph == 2)])
    c = 1.0 / medD
    dW = np.zeros_like(W9)
    for tw, av in PAIRS:
        dW[tw, units] += c
        dW[av, units] -= c
    qn = q0 + h @ dW.T
    d_tw = (h @ dW.T)[:, 1]
    P(f"\n=== EDIT with detector {name}: median detector activation in HIGH DOWN rows {medD:.2f} -> c = {c:.4f}")
    for rname, rm in (("HIGH", qmax > 20), ("LOW", qmax <= 20)):
        for pname, pm in (("DOWN", ph == 2), ("UP", ph == 1), ("GROUND", ph == 0)):
            m = valid & rm & pm
            P(f"   twin gain (= A-variant loss) {rname:4s} {pname:6s}: median {np.median(d_tw[m]):.2f}  "
              f"p75 {np.percentile(d_tw[m], 75):.2f}  p90 {np.percentile(d_tw[m], 90):.2f}  frac>0 {np.mean(d_tw[m] > 0):.2f}")
    report(name, qn)
# oracle reference
qo = q0.copy()
mD = ph == 2
for tw, av in PAIRS:
    qo[mD, tw] += 1.0
    qo[mD, av] -= 1.0
P("\n=== ORACLE reference (labels, not weights): +1 twins / -1 A-variants on exactly the DOWN rows")
report("oracle", qo)
(OUT / "edit_effect.txt").write_text("\n".join(lines), encoding="utf-8")
