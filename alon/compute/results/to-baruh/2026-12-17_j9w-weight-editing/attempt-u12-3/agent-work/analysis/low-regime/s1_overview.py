"""Overview of the low regime (Qmax <= 5) in call 000: per episode, x histograms, transitions."""
import numpy as np

from lr_common import NAMES, basic, regime

d = basic()
ep, x, qmax, act, rnd, pos = d["ep"], d["x"], d["qmax"], d["act"], d["rnd"], d["pos"]
reg = regime(qmax)
low = reg == "low"
print("rows", d["n"], "low", low.sum(), "mid", (reg == "mid").sum(), "high", (reg == "high").sum())
print("valid(rebuildable)", d["valid"].sum())
print("\nper episode: len end max_x | #low #mid #high | first low pos (x) | low rows by x-bin")
for r in d["res"]["episodes"]:
    e = r["episode"]
    m = ep == e
    lo = np.flatnonzero(m & low)
    first = f"{pos[lo[0]]:4d} (x {x[lo[0]]:4d})" if len(lo) else "   -        "
    xs = x[lo]
    bins = {}
    for v in xs:
        b = int(v // 25 * 25)
        bins[b] = bins.get(b, 0) + 1
    top = sorted(bins.items(), key=lambda kv: -kv[1])[:4]
    print(f"ep {e:2d} len {m.sum():4d} {r['end']:10s} max {r['max_x']:4d} | {len(lo):4d} {np.sum(m & (reg=='mid')):4d} "
          f"{np.sum(m & (reg=='high')):4d} | first low {first} | " + " ".join(f"{b}:{c}" for b, c in top))

print("\nlow-regime x histogram (25 px bins):")
h, edges = np.histogram(x[low], bins=np.arange(0, 1900, 25))
for c, e0 in zip(h, edges[:-1]):
    if c:
        print(f"  x {e0:4d}-{e0+24:4d}: {c}")
print("\nQmax distribution in low rows: pct", np.percentile(qmax[low], [0, 1, 5, 25, 50, 75, 95, 99, 100]).round(2))
print("policy action histogram, low rows:", {NAMES[a]: int(c) for a, c in enumerate(np.bincount(act[low & ~rnd], minlength=12)) if c})
print("argmax histogram, low rows:", {NAMES[a]: int(c) for a, c in enumerate(np.bincount(d['q'][low].argmax(1), minlength=12)) if c})
for name in ("mid", "high"):
    s = reg == name
    print(f"argmax histogram, {name} rows:", {NAMES[a]: int(c) for a, c in enumerate(np.bincount(d['q'][s].argmax(1), minlength=12)) if c})
