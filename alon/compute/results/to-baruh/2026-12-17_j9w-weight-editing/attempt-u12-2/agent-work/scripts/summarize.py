"""Summarize one scoring call: python summarize.py CALL [--tail N]"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]

p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("--tail", type=int, default=16)
p.add_argument("--episodes", type=str, default="")
a = p.parse_args()
folder = ROOT / "log" / "calls" / f"{a.call:03d}"
res = json.loads((folder / "result.json").read_text())
t = dict(np.load(folder / "trace.npz"))
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print(f"call {a.call} score {res['score']} median {res['median']} max {res['max']} finished {res['finished_level']}")
print("decisions recorded:", len(ep))
rows = res["episodes"]
for r in rows:
    print(f"ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']}")
mx = np.array([r["max_x"] for r in rows])
print("sorted max_x:", sorted(mx.tolist()))
print("end counts:", {e: sum(r["end"] == e for r in rows) for e in ("flag", "died", "time_limit")})

# overall action histogram (greedy only)
g = ~rnd
h = np.bincount(act[g], minlength=12)
print("greedy action histogram:", {NAMES[i]: int(h[i]) for i in range(12) if h[i]})
# by x bins
bins = np.arange(0, 3400, 200)
print("greedy action share by x bin (bin start: counts of top actions)")
for b0 in bins:
    m = g & (x >= b0) & (x < b0 + 200)
    if m.sum() == 0:
        continue
    hh = np.bincount(act[m], minlength=12)
    top = np.argsort(-hh)[:4]
    print(f"  x {b0:4d}-{b0+200:4d}: n={m.sum():5d} " + ", ".join(f"{NAMES[i]}:{hh[i]}" for i in top if hh[i]))

sel = [int(s) for s in a.episodes.split(",") if s] if a.episodes else [r["episode"] for r in rows if r["end"] != "flag"]
for e in sel:
    r = rows[e]
    m = np.flatnonzero(ep == e)
    print(f"\n=== episode {e}: end {r['end']} max_x {r['max_x']} len {r['length']} (start {r['start_steps']})")
    for i in m[-a.tail:]:
        order = np.argsort(-q[i])
        top = ", ".join(f"{NAMES[j]}={q[i][j]:.3f}" for j in order[:3])
        print(f"  step {step[i]:4d} x {x[i]:4d} act {NAMES[act[i]]:6s}{' RANDOM' if rnd[i] else '       '} | {top} | gap {q[i][order[0]]-q[i][order[1]]:.3f}")
