"""Offline check of an edited network on the recorded states of call 000.
python offline.py EDIT.npz [--detail]
Recomputes hidden = relu(feat @ W7.T + b7) and Q for base and edit, compares greedy actions."""
import sys

import numpy as np

from common import load, hidden_from, SHORT

d = load(feat=True)
ep, x, q, act, rnd, rmax, step = d["ep"], d["x"], d["q"], d["act"], d["rnd"], d["rmax"], d["step"]
feat = d["feat"]
base = d["w"]
edit = dict(np.load(sys.argv[1]))
detail = "--detail" in sys.argv

Hb = hidden_from(feat, base["7.weight"], base["7.bias"])
Qb = Hb @ base["9.weight"].T + base["9.bias"]
same_w7 = np.array_equal(base["7.weight"], edit["7.weight"]) and np.array_equal(base["7.bias"], edit["7.bias"])
He = Hb if same_w7 else hidden_from(feat, edit["7.weight"], edit["7.bias"])
Qe = He @ edit["9.weight"].T + edit["9.bias"]
ab, ae = Qb.argmax(1), Qe.argmax(1)
print("check base recompute vs trace: max|dQ| exact rows %.2e, argmax agree %.4f" %
      (np.abs(Qb - q)[d["exact"]].max(), (ab == q.argmax(1)).mean()))
ch = ab != ae
g = ~rnd
print(f"changed greedy actions: {ch.sum()} of {len(ch)} rows ({(ch & g).sum()} on non-random rows)")
S = Hb[:, [349, 322, 367, 379]].sum(1)
mq = Qb.max(1)
print("by mode (S = H349+H322+H367+H379):")
for nm, m in (("S>=30", S >= 30), ("15-30", (S >= 15) & (S < 30)), ("5-15", (S >= 5) & (S < 15)), ("0-5", (S > 0) & (S < 5)), ("S=0", S == 0)):
    print(f"  {nm:6s} n={m.sum():5d} changed={ch[m].sum():5d} ({ch[m].mean() if m.any() else 0:.3f})")
print("by x bin (changed / n):")
for b in range(0, 2000, 100):
    m = (x >= b) & (x < b + 100)
    if m.sum():
        print(f"  x {b:4d}-{b+100:4d}: {ch[m].sum():5d} / {m.sum():5d}" + (f"   (Q>40: {ch[m & (mq > 40)].sum()} / {(m & (mq > 40)).sum()})"))
T = np.zeros((12, 12), int)
for i in np.flatnonzero(ch):
    T[ab[i], ae[i]] += 1
print("transition old -> new (rows old, cols new):")
print("       " + " ".join(f"{s:>5s}" for s in SHORT))
for a in range(12):
    if T[a].sum():
        print(f"  {SHORT[a]:>4s} " + " ".join(f"{v:5d}" for v in T[a]))
G = {
    "p4pipe": (rmax < 905) & (x >= 880) & (x <= 900) & (mq < 15),
    "p4mid": (rmax < 905) & (rmax >= 880) & (x >= 826) & (x < 880) & (mq < 10),
    "p4edge": (rmax < 905) & (rmax >= 880) & (x >= 800) & (x <= 825) & (mq < 10),
    "p4appr": (rmax < 905) & (x >= 840) & (x <= 900) & (mq >= 15),
    "p3pipe": (rmax <= 724) & (x >= 700) & (x <= 723) & (mq < 10),
    "p3edge": (rmax <= 724) & (x >= 605) & (x <= 615) & (mq < 10),
    "normal(Q>40)": mq > 40,
}
print("new greedy action distribution per group (base -> edit):")
for k, m in G.items():
    hb = np.bincount(ab[m], minlength=12)
    he = np.bincount(ae[m], minlength=12)
    print(f"  {k:12s} n={m.sum():5d} changed={ch[m].sum():5d} | base: " + ", ".join(f"{SHORT[i]}:{hb[i]}" for i in np.argsort(-hb)[:4] if hb[i]) +
          " | edit: " + ", ".join(f"{SHORT[i]}:{he[i]}" for i in np.argsort(-he)[:4] if he[i]))
if detail:
    print("changed rows with Q>20 (ep step x base->edit, margin of new choice):")
    for i in np.flatnonzero(ch & (mq > 20)):
        srt = np.sort(Qe[i])
        print(f"  ep {ep[i]:2d} step {step[i]:4d} x {x[i]:5d} Qmax {mq[i]:6.1f} S {S[i]:5.1f} {SHORT[ab[i]]:>4s} -> {SHORT[ae[i]]:>4s} "
              f"(new margin {srt[-1]-srt[-2]:.2f}){' RANDOM' if rnd[i] else ''}")
np.save(sys.argv[1].replace(".npz", "_ae.npy"), ae)
np.save(sys.argv[1].replace(".npz", "_ab.npy"), ab)
