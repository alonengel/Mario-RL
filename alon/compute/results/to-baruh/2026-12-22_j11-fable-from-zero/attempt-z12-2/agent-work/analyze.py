"""Look at what happened in a scoring call (statistics / inspection only; nothing is fitted).

    python work/analyze.py CALL                 summary of all games
    python work/analyze.py CALL EP [N]          last N (default 14) decisions of game EP as text maps
    python work/analyze.py CALL EP A B          decisions with step index A..B of game EP
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SYM = np.array(list(".#eM"))


def load(call):
    folder = ROOT / "log" / "calls" / f"{int(call):03d}"
    return json.loads((folder / "result.json").read_text()), np.load(folder / "trace.npz")


def show(pics, heads):
    """several maps side by side"""
    lines = ["   ".join(h.ljust(16)[:16] for h in heads)]
    for r in range(13):
        lines.append("   ".join("".join(SYM[p[r]]) for p in pics))
    print("\n".join(lines))
    print()


def main():
    res, t = load(sys.argv[1])
    ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
    if len(sys.argv) == 2:
        print("score", res["score"], "median", res["median"], "max", res["max"], "finished", res["finished_level"])
        for r in res["episodes"]:
            m = ep == r["episode"]
            a = act[m]
            last_x = x[m][-1] if m.any() else -1
            print(f"ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} "
                  f"last_x {last_x:4d} {r['end']:10s} actions " + " ".join(f"{k}:{int((a == k).sum())}" for k in np.unique(a)))
        return
    e = int(sys.argv[2])
    m = np.flatnonzero(ep == e)
    if len(sys.argv) >= 5:
        a, b = int(sys.argv[3]), int(sys.argv[4])
        m = m[(step[m] >= a) & (step[m] <= b)]
    else:
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 14
        m = m[-n:]
    for i in range(0, len(m), 7):
        idx = m[i:i + 7]
        show([pic[j] for j in idx], [f"s{step[j]} x{x[j]} a{act[j]}{'*' if rnd[j] else ''}" for j in idx])


if __name__ == "__main__":
    main()
