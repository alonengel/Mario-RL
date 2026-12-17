"""Offline effect of a candidate RELATIVE TO a reference network (e.g. step 1) on a recorded call.
python eval_vs.py CAND.npz REF.npz CALL [--list]
Hidden from the call's own recorded network via exact forward (Linear 7 of cand/ref must equal base here)."""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace, load_weights, run_forward

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
cand, ref = load_weights(sys.argv[1]), load_weights(sys.argv[2])
call = int(sys.argv[3])
base = load_weights(ROOT / "base.npz")
for k in ("7.weight", "7.bias"):
    assert (cand[k] == base[k]).all() and (ref[k] == base[k]).all(), "Linear 7 differs; this script assumes W9-only edits"
t, _ = load_trace(call)
rows, _, h = run_forward(base, t)  # hidden is identical for all W9-only variants
h = h.astype(np.float64)
qr = h @ ref["9.weight"].T.astype(np.float64) + ref["9.bias"]
qc = h @ cand["9.weight"].T.astype(np.float64) + cand["9.bias"]
ar, ac = qr.argmax(1), qc.argmax(1)
qmax = qr.max(1)
ep, act, x, rnd = t["episode"], t["action"], t["x_before"], t["random"]
prevA = np.array([bool(HAS_A[act[r - 1]]) if r > 0 and ep[r - 1] == ep[r] else False for r in rows])
ch = ar != ac
reg = np.where(qmax <= 5, "LOW", np.where(qmax <= 50, "MID", "HIGH"))
print(f"call {call}: changed {ch.sum()}/{len(rows)}", {g: int((ch & (reg == g)).sum()) for g in ("LOW", "MID", "HIGH")})
cats = {}
for j in np.flatnonzero(ch):
    o, n = ar[j], ac[j]
    if HAS_A[o] != HAS_A[n]:
        k = "A-STATE CHANGED: " + ("press/hold removed" if HAS_A[o] else "press/hold added") + (" (A held before)" if prevA[j] else " (A free before)")
    else:
        k = f"same A state: {NAMES[o]}->{NAMES[n]}"
    cats.setdefault((reg[j], k), []).append(j)
for (g, k), js in sorted(cats.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
    print(f"  {g:4s} {len(js):4d}  {k}")
    if "--list" in sys.argv and (g != "LOW" or "A-STATE" in k):
        for j in js[:30]:
            r = rows[j]
            print(f"         ep {ep[r]:2d} pos {t['step'][r]:4d} x {x[r]:4d} {NAMES[ar[j]]:6s}->{NAMES[ac[j]]:6s} "
                  f"Qmax {qmax[j]:5.1f} gap {qr[j, ar[j]] - qr[j, ac[j]]:5.2f}{' (rnd row)' if rnd[r] else ''}")
# first policy decision that changes, per game
first = {}
for j in np.flatnonzero(ch & ~rnd[rows]):
    e = ep[rows[j]]
    if e not in first:
        first[e] = (t["step"][rows[j]], x[rows[j]], NAMES[ar[j]], NAMES[ac[j]])
print(f"games whose policy changes: {len(first)}:", " ".join(f"e{e}@x{v[1]}" for e, v in sorted(first.items())))
