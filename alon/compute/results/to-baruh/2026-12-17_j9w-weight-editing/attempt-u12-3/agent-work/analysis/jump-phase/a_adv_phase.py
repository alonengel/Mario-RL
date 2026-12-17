"""Step 4: A-advantage by phase and regime; landings with A held and blocked jump attempts.
A-advantage of a chosen A-action a = Q[a] - Q[twin(a)], twins 2->1, 4->3, 5->0, 7->6, 9->8 (policy decisions only).
Landing event at row k: phase(k) = DOWN and phase(k+1) = GROUND (LAND flag); 'A held at landing' = a_k holds A.
Blocked attempt: a_{k+1} also holds A (the net wants an A-action on the ground but A was never released, so no jump).
Writes a_adv_phase.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace, stack_index  # noqa: E402

OUT = Path(__file__).resolve().parent
TWIN = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}
HAS_A = np.array([a in TWIN for a in range(12)])
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
ph, valid, land = lab["phase"], lab["valid"], lab["land"]
q, act, rnd, ep, x = t["q"], t["action"], t["random"], t["episode"], t["x_before"]
_, _, pos = stack_index(t)
qmax = q.max(1)
n = len(ph)
stuck = np.isin(ep, [3, 4, 15, 24, 28])
lines = []


def P(s=""):
    lines.append(s)
    print(s)


def pct(v):
    return "n=%5d p10 %6.2f p25 %6.2f med %6.2f p75 %6.2f p90 %6.2f" % (len(v), *np.percentile(v, [10, 25, 50, 75, 90])) \
        if len(v) else "n=0"


adv = np.full(n, np.nan)
for i in range(n):
    if HAS_A[act[i]]:
        adv[i] = q[i, act[i]] - q[i, TWIN[act[i]]]
# best A-action vs best non-A action (all decisions)
bestA = q[:, [2, 4, 5, 7, 9]].max(1)
bestN = q[:, [0, 1, 3, 6, 8, 10, 11]].max(1)
gapA = bestA - bestN
P("=== A-advantage Q[a]-Q[twin] of CHOSEN A-actions (policy decisions), by phase and regime")
for rname, rm in (("HIGH Qmax>20", qmax > 20), ("LOW Qmax<=20", qmax <= 20)):
    for pname, pm in (("GROUND", ph == 0), ("UP", ph == 1), ("DOWN", ph == 2), ("LAND(last DOWN)", land)):
        m = valid & rm & pm & ~rnd & HAS_A[act]
        P(f" {rname:13s} {pname:15s} {pct(adv[m])}  frac<0.5 {np.mean(adv[m] < 0.5) if m.any() else 0:.2f}")
P("\n=== share of policy decisions that hold A, by phase and regime (and best-A minus best-non-A gap)")
for rname, rm in (("HIGH Qmax>20", qmax > 20), ("LOW Qmax<=20", qmax <= 20)):
    for pname, pm in (("GROUND", ph == 0), ("UP", ph == 1), ("DOWN", ph == 2), ("LAND", land)):
        m = valid & rm & pm & ~rnd
        P(f" {rname:13s} {pname:7s} n={m.sum():5d} holds A {np.mean(HAS_A[act[m]]):.2f}   gap(bestA-bestNonA) "
          f"med {np.median(gapA[m]):6.2f} p10 {np.percentile(gapA[m], 10):6.2f} p90 {np.percentile(gapA[m], 90):6.2f}")
P("\n=== chosen action histogram in DOWN rows (policy), by regime")
for rname, rm in (("HIGH", qmax > 20), ("LOW", qmax <= 20)):
    m = valid & rm & (ph == 2) & ~rnd
    hst = np.bincount(act[m], minlength=12)
    P(f" {rname}: " + " ".join(f"{NAMES[a]}:{hst[a]}" for a in range(12) if hst[a]))

# ---- landings
P("\n=== landings (DOWN at k, GROUND at k+1)")
nxt_ok = np.r_[ep[1:] == ep[:-1], False]
L = np.flatnonzero(land & valid)
for sname, sm in (("all episodes", np.ones(n, bool)), ("excluding 5 time-out episodes", ~stuck),
                  ("HIGH (Qmax>20 at k)", qmax > 20), ("LOW (Qmax<=20 at k)", qmax <= 20)):
    LL = L[sm[L]]
    heldA = HAS_A[act[LL]]
    nextA = HAS_A[act[LL + 1]]
    P(f" {sname}: landings {len(LL)}; landed with A held (a_k has A): {heldA.sum()} ({np.mean(heldA):.2f})")
    P(f"    of those, a_k+1 also holds A (blocked jump attempt on the ground): {(heldA & nextA).sum()} "
      f"({np.mean(nextA[heldA]) if heldA.any() else 0:.2f});  landed with A released: {(~heldA).sum()}, "
      f"a_k+1 holds A (= a real press, jump starts): {(~heldA & nextA).sum()}")
    # decisions on the ground until the next take-off (GROUND->UP), or until the episode ends / leaves ground otherwise
    waits = {True: [], False: []}
    blocked_steps = {True: [], False: []}
    for k in LL:
        j = k + 1
        b = 0
        while j < n and ep[j] == ep[k] and ph[j] == 0:
            if HAS_A[act[j]] and j > 0 and HAS_A[act[j - 1]]:
                b += 1  # wants A but A held from the previous decision -> cannot start a jump
            j += 1
        took_off = j < n and ep[j] == ep[k] and ph[j] == 1
        waits[bool(HAS_A[act[k]])].append((j - (k + 1)) if took_off else -1)
        blocked_steps[bool(HAS_A[act[k]])].append(b)
    for held in (True, False):
        w = np.array(waits[held])
        if len(w) == 0:
            continue
        tk = w[w >= 0]
        P(f"    landed with A {'HELD    ' if held else 'RELEASED'}: n={len(w)}  took off again from this ground stretch: "
          f"{len(tk)}; ground decisions before take-off: med {np.median(tk) if len(tk) else float('nan'):.0f} "
          f"mean {tk.mean() if len(tk) else float('nan'):.1f}; blocked A-decisions on that ground stretch: "
          f"mean {np.mean(blocked_steps[held]):.1f}, total {int(np.sum(blocked_steps[held]))}")
# examples of landing with A held followed by long blocked stretches (outside the time-out episodes)
P("\n examples (outside time-out episodes) of landing with A held, then >= 2 blocked A-decisions on the ground:")
cnt = 0
for k in L:
    if stuck[k] or not HAS_A[act[k]]:
        continue
    j, b = k + 1, 0
    while j < n and ep[j] == ep[k] and ph[j] == 0:
        if HAS_A[act[j]] and HAS_A[act[j - 1]]:
            b += 1
        j += 1
    if b >= 2 and cnt < 12:
        cnt += 1
        seq = " ".join(f"{NAMES[act[i]]}{'*' if rnd[i] else ''}" for i in range(k, min(j + 1, k + 9)))
        P(f"  ep {ep[k]:2d} pos {pos[k]:4d} x {x[k]:4d} Qmax {qmax[k]:6.1f} blocked {b}: {seq}")
(OUT / "a_adv_phase.txt").write_text("\n".join(lines), encoding="utf-8")
