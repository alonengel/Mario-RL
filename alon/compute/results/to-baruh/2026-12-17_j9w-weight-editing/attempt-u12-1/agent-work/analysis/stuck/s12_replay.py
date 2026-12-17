"""Offline replay of a candidate edit on the recorded observations of call 0 (no game is played).
Usage: python work/analysis/stuck/s12_replay.py CAND [--list N]
Reports, by situation and by episode, how many greedy decisions change, the old->new transitions,
A-press/release changes, and lists changed decisions outside stuck situations (collateral)."""
import sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, qnew, forward_rows, base, SHORT, HOLDS_A, HOLDS_R, HOLDS_L, SITS  # noqa: E402
from cands import CANDS  # noqa: E402

name = sys.argv[1]
nlist = int(sys.argv[sys.argv.index("--list") + 1]) if "--list" in sys.argv else 40
D = load(0)
w0 = base()
w = {k: v.copy() for k, v in w0.items()}
w = CANDS[name](w)
changed7 = any(not np.array_equal(w[k], w0[k]) for k in ("7.weight", "7.bias"))
if changed7:
    Qn, Hn = forward_rows(w, D["tr"], D["rows"])
else:
    Qn, Hn = qnew(w["9.weight"], w["9.bias"], D["H"]), D["H"]
Q0 = D["Q"]
g0, g1 = Q0.argmax(1), Qn.argmax(1)
ch = g0 != g1
lab, ep, st, xb, z = D["lab"], D["ep"], D["st"], D["xb"], D["z"]
diff = {k: (w[k].astype(np.float64) - w0[k]) for k in ("7.weight", "7.bias", "9.weight", "9.bias")}
print(f"candidate {name}: changed entries " + ", ".join(f"{k}: {int((v != 0).sum())} (L2 {np.sqrt((v**2).sum()):.3f})" for k, v in diff.items()))
print(f"valid rows {len(g0)}; greedy changed {ch.sum()} ({ch.mean():.1%})")
print(f"{'situation':12s} {'n':>5s} {'chg':>5s} {'%':>6s} {'A->noA':>6s} {'noA->A':>6s} {'R gain':>6s} {'L lost':>6s} | top transitions old>new")
for s in SITS:
    m = lab == s
    if m.sum() == 0:
        continue
    c = ch & m
    a2n = (c & HOLDS_A[g0] & ~HOLDS_A[g1]).sum()
    n2a = (c & ~HOLDS_A[g0] & HOLDS_A[g1]).sum()
    rgain = (c & ~HOLDS_R[g0] & HOLDS_R[g1]).sum()
    llost = (c & HOLDS_L[g0] & ~HOLDS_L[g1]).sum()
    tc = Counter(zip(g0[c], g1[c])).most_common(6)
    ts = " ".join(f"{SHORT[a]}>{SHORT[b]}:{n}" for (a, b), n in tc)
    print(f"{s:12s} {m.sum():5d} {c.sum():5d} {c.sum()/m.sum():6.1%} {a2n:6d} {n2a:6d} {rgain:6d} {llost:6d} | {ts}")
# new greedy distribution in stuck situations
print("new greedy action distribution per stuck situation:")
for s in ["P2TOP", "GAP23", "P3BASE", "EDGE812", "P4BASE", "GAP12"]:
    m = lab == s
    c0 = np.bincount(g0[m], minlength=12)
    c1 = np.bincount(g1[m], minlength=12)
    print(f"  {s:8s} base: " + " ".join(f"{SHORT[a]}:{c0[a]}" for a in range(12) if c0[a]) + "  ->  new: " + " ".join(f"{SHORT[a]}:{c1[a]}" for a in range(12) if c1[a]))
# margin of the new greedy in stuck situations
print("new top-1 minus top-2 gap (median) per stuck situation:",
      {s: round(float(np.median(np.diff(np.sort(Qn[lab == s], 1)[:, -2:], axis=1))), 3) for s in ["P2TOP", "GAP23", "P3BASE", "EDGE812", "P4BASE", "GAP12"]})
# per episode: non-stuck changes before the episode max x was first reached, and after
print("per episode: changed decisions [non-stuck rows before max-x reached | non-stuck after | stuck rows]")
res = D["res"]
line = []
for e in range(30):
    m = ep == e
    if m.sum() == 0:
        continue
    mx = res["episodes"][e]["max_x"]
    reach = np.flatnonzero(m & (xb >= mx - 2))
    first = st[reach[0]] if len(reach) else 10**9
    ns = m & (Q0.max(1) >= 5)
    pre = (ch & ns & (st < first)).sum()
    post = (ch & ns & (st >= first)).sum()
    stk = (ch & m & (Q0.max(1) < 5)).sum()
    line.append(f"ep{e}:{pre}|{post}|{stk}")
print("  " + "  ".join(line))
# collateral list
cl = np.flatnonzero(ch & ~np.isin(lab, ["P2TOP", "GAP23", "P3BASE", "EDGE812", "P4BASE", "GAP12", "STUCK_OTHER"]))
print(f"changed non-stuck decisions: {len(cl)} (listing up to {nlist})")
for i in cl[:nlist]:
    q0 = Q0[i]
    o = np.sort(q0)
    print(f"   ep {ep[i]:2d} step {st[i]:4d} x {xb[i]:4d} {lab[i]:7s} feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:5.1f} g{int(z['on_ground'][i])} "
          f"ap{z['a_held_prev'][i]:2d} qmax {q0.max():6.2f} base {SHORT[g0[i]]:>3s} (gap {o[-1]-o[-2]:.2f}) -> new {SHORT[g1[i]]:>3s} | "
          f"h349 {D['H'][i,349]:5.1f} h367 {D['H'][i,367]:5.1f} | taken {SHORT[D['tr']['action'][D['rows'][i]]]}{'*' if D['tr']['random'][D['rows'][i]] else ''}")
