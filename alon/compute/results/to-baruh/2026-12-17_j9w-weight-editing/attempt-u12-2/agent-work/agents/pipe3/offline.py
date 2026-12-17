"""Offline check of an edit on the recorded states (call 000).
Usage: python offline.py EDIT_NPZ [--list REGION] ; EDIT_NPZ is a full weight file (like base.npz with changes).
Recomputes Q = relu(feat @ W7.T + b7) @ W9.T + b9 on rows with exact features and compares greedy actions
(argmax, ties -> lowest index) with the base network. Reports changes by x range and by situation."""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
p = argparse.ArgumentParser()
p.add_argument("edit")
p.add_argument("--list", default="", help="comma list of x ranges lo-hi to list changed rows, e.g. 600-760")
p.add_argument("--maxlist", type=int, default=80)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
exact = fz["exact"]
x, ep, step, act, rnd, qrec = t["x_before"], t["episode"], t["step"], t["action"], t["random"], t["q"]
h, sg = ph["h"], ph["since_ground"]
base = dict(np.load(ROOT / "base.npz"))
ed = dict(np.load(a.edit))
for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
    d = ed[k].astype(np.float64) - base[k].astype(np.float64)
    nz = np.flatnonzero(np.abs(d.ravel()) > 0)
    print(f"{k}: {len(nz)} changed entries, max |change| {np.abs(d).max():.4f}, dtype {ed[k].dtype}")


def qvals(w):
    Hh = np.maximum(F @ w["7.weight"].T.astype(np.float32) + w["7.bias"].astype(np.float32), 0)
    return Hh @ w["9.weight"].T.astype(np.float32) + w["9.bias"].astype(np.float32), Hh


q0, H0 = qvals(base)
q1, H1 = qvals(ed)
g0, g1 = q0.argmax(1), q1.argmax(1)
ok = exact & ~rnd
chg = ok & (g0 != g1)
print(f"rows (exact, non-random): {ok.sum()}  greedy changes: {chg.sum()} ({chg.sum() / ok.sum() * 100:.2f}%)")
print(f"check: base Q vs recorded max diff on exact rows {np.abs(q0[exact] - qrec[exact]).max():.2e}")
normal = qrec.max(1) > 40
print(f"changes in 'normal' states (recorded maxQ>40): {(chg & normal).sum()} of {(ok & normal).sum()}")
bins = [0, 400, 560, 640, 700, 715, 724, 800, 890, 900, 3300]
print("changes by x range: " + "  ".join(f"[{bins[i]},{bins[i + 1]}): {(chg & (x >= bins[i]) & (x < bins[i + 1])).sum()}/{(ok & (x >= bins[i]) & (x < bins[i + 1])).sum()}" for i in range(len(bins) - 1)))
# transitions
pairs = {}
for i in np.flatnonzero(chg):
    k = (SHORT[g0[i]], SHORT[g1[i]])
    pairs[k] = pairs.get(k, 0) + 1
print("transitions (old->new):", sorted(pairs.items(), key=lambda kv: -kv[1])[:20])
aflip = chg & (HASA[g0] != HASA[g1])
print(f"changes that flip A-holding: {aflip.sum()}  (noA->A {(aflip & HASA[g1]).sum()}, A->noA {(aflip & HASA[g0]).sum()})")
fa = np.load(ROOT / "work" / "agents" / "pipe3" / "firstpass.npy")
print(f"changes in first-approach rows (x>=560 until pipe 3 passed/stuck): {(chg & fa).sum()} of {(ok & fa).sum()}")
hi_q = chg & (qrec.max(1) > 20)
print(f"changes where recorded maxQ>20 (not stuck): {hi_q.sum()}")
for i in np.flatnonzero(hi_q)[: a.maxlist]:
    print(f"   ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} h {h[i]:5.0f} sg {sg[i]:2d}  {SHORT[g0[i]]:4s}->{SHORT[g1[i]]:4s}  "
          f"maxQ {q0[i].max():6.1f}  old margin {np.sort(q0[i])[-1] - np.sort(q0[i])[-2]:5.2f} new margin {np.sort(q1[i])[-1] - np.sort(q1[i])[-2]:5.2f}{'  FA' if fa[i] else ''}")
rec_g = qrec.argmax(1)
print(f"sanity: base recomputed greedy != recorded greedy on exact non-random rows: {(ok & (g0 != rec_g)).sum()}")
if a.list:
    for rng in a.list.split(","):
        lo, hi = [int(v) for v in rng.split("-")]
        m = np.flatnonzero(chg & (x >= lo) & (x <= hi))
        print(f"--- changed rows with x in [{lo},{hi}]: {len(m)}")
        for i in m[: a.maxlist]:
            print(f"   ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} h {h[i]:5.0f} sg {sg[i]:2d}  {SHORT[g0[i]]:4s}->{SHORT[g1[i]]:4s}  "
                  f"maxQ {q0[i].max():6.1f}  margin new {np.sort(q1[i])[-1] - np.sort(q1[i])[-2]:5.2f}")
np.savez(ROOT / "work" / "agents" / "pipe3" / "offline_last.npz", g0=g0, g1=g1, q0=q0, q1=q1, chg=chg)
