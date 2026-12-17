"""Overview of stuck states (max Q < 5) per episode in call 0.
Usage: python work/analysis/stuck/s01_overview.py [CALL]
Prints per episode: rows, stuck rows, stuck x-regions, stuck segments (runs of consecutive stuck rows)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr = load_call(call)
z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
ep, st, xb, q, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["q"], tr["action"], tr["random"]
qmax = q.max(1)
stuck = qmax < 5
print("rows", len(ep), "stuck", stuck.sum(), f"({stuck.mean():.1%})")
bins = [0, 400, 600, 640, 700, 760, 800, 900, 1000, 4000]
print("stuck x histogram", dict(zip([f"{a}-{b}" for a, b in zip(bins[:-1], bins[1:])], np.histogram(xb[stuck], bins)[0].tolist())))
for e in range(len(res["episodes"])):
    m = np.flatnonzero(ep == e)
    r = res["episodes"][e]
    s = stuck[m]
    line = f"ep {e:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']:10s} rows {len(m):4d} stuck {s.sum():4d}"
    if s.sum():
        # segments
        segs = []
        i = 0
        while i < len(m):
            if s[i]:
                j = i
                while j + 1 < len(m) and s[j + 1]:
                    j += 1
                segs.append((i, j))
                i = j + 1
            else:
                i += 1
        line += f" segs {len(segs)}"
        print(line)
        for (i, j) in segs:
            rows = m[i:j + 1]
            xs = xb[rows]
            ac = np.bincount(act[rows][~rnd[rows]], minlength=12)
            acs = " ".join(f"{NAMES[a]}:{c}" for a, c in enumerate(ac) if c)
            nr = rnd[rows].sum()
            after = m[j + 1] if j + 1 < len(m) else -1
            aft = f"next x {xb[after]} q {qmax[after]:.1f}" if after >= 0 else "episode end"
            print(f"    steps {st[rows[0]]:4d}-{st[rows[-1]]:4d} n {len(rows):4d} x {xs.min()}-{xs.max()} (mode {np.bincount(xs).argmax()}) rand {nr:3d} | {acs} | {aft}")
    else:
        print(line)
