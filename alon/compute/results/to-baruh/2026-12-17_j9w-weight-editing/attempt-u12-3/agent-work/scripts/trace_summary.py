"""Summarize a scoring call: python trace_summary.py CALLNUM [--tail N]"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def load(call):
    folder = ROOT / "log" / "calls" / f"{int(call):03d}"
    t = dict(np.load(folder / "trace.npz"))
    res = json.loads((folder / "result.json").read_text())
    return t, res


def main():
    call = sys.argv[1]
    tail = int(sys.argv[sys.argv.index("--tail") + 1]) if "--tail" in sys.argv else 12
    t, res = load(call)
    ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
    print(f"call {call}: score {res['score']} median {res['median']} max {res['max']} finished {res['finished_level']}")
    print("rows", len(ep))
    pol = ~rnd
    hist = np.bincount(a[pol], minlength=12)
    print("policy action histogram:", {NAMES[i]: int(hist[i]) for i in range(12) if hist[i]})
    ends = {}
    for r in res["episodes"]:
        ends.setdefault(r["end"], []).append(r["max_x"])
    for k, v in ends.items():
        print(f"end={k}: n={len(v)} max_x={sorted(v)}")
    print()
    for r in res["episodes"]:
        e = r["episode"]
        m = ep == e
        xe, ae, re_, qe = x[m], a[m], rnd[m], q[m]
        # stuck: longest stretch where running max x does not increase
        runmax = np.maximum.accumulate(xe)
        best_len, best_at, cur, start = 0, 0, 0, 0
        for i in range(1, len(runmax)):
            if runmax[i] <= runmax[i - 1]:
                cur += 1
                if cur > best_len:
                    best_len, best_at = cur, runmax[i]
            else:
                cur = 0
        print(f"ep {e:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} end {r['end']:10s} "
              f"policy-steps {int(m.sum()):4d}  longest-no-progress {best_len:4d} at x~{best_at}")
        if tail:
            for i in range(max(0, len(xe) - tail), len(xe)):
                top = np.argsort(-qe[i])[:3]
                qs = " ".join(f"{NAMES[j]}={qe[i, j]:.3f}" for j in top)
                print(f"      x {xe[i]:4d} act {NAMES[ae[i]]:6s}{' (rnd)' if re_[i] else '      '} top: {qs}")


if __name__ == "__main__":
    main()
