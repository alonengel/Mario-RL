"""G1 overview for calls 0 and 1: per-episode first recorded x, early jump starts (x < 236), take-off near the
first Goomba, and outcome. Also checks that the G1-death games are identical in both calls.
Usage: python work/analysis/g1/g00_overview.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


for call in (0, 1):
    res, tr, z = load(call)
    print(f"\n===== call {call}: rows {len(tr['episode'])}; state keys {len(z)}")
    if call == 0:
        print(sorted(z.keys()))
    act = tr["action"]
    for e in range(30):
        m = np.flatnonzero(tr["episode"] == e)
        mx = res["episodes"][e]["max_x"]
        out = []
        for k, i in enumerate(m):
            x = tr["x_before"][i]
            if x >= 330:
                break
            if HA[act[i]] and z["a_held_prev"][i] == 0 and (z["on_ground"][i] or z["landing"][i]):
                j = k
                while j < len(m) and HA[act[m[j]]]:
                    j += 1
                out.append(f"{x}{'*' if tr['random'][i] else ''}(h{j-k},aP{z['a_pref'][i]:+.1f})")
        print(f"ep {e:2d} max {mx:5d} first x {tr['x_before'][m[0]]:3d} step0 {tr['step'][m[0]]:3d} | js: " + " ".join(out))

# identical check for the G1 games
r0, t0, _ = load(0)
r1, t1, _ = load(1)
for e in range(30):
    m0 = np.flatnonzero(t0["episode"] == e)
    m1 = np.flatnonzero(t1["episode"] == e)
    n = min(len(m0), len(m1))
    same_a = t0["action"][m0[:n]] == t1["action"][m1[:n]]
    same_x = t0["x_before"][m0[:n]] == t1["x_before"][m1[:n]]
    d = np.flatnonzero(~(same_a & same_x))
    first = d[0] if len(d) else None
    s = f"first diff at k {first} step {t0['step'][m0[first]]} x {t0['x_before'][m0[first]]}" if first is not None else "identical"
    print(f"ep {e:2d}: len {len(m0)} vs {len(m1)}; {s}")
