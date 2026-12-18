"""Look at a scoring call: where the games ended and what the last decisions looked like.

    python work/analyze.py CALL                 summary of every game
    python work/analyze.py CALL ep EP [N] [K]   the last N decisions of game EP (every K-th map printed)
    python work/analyze.py CALL at EP STEP [N]  N decisions of game EP starting at decision STEP
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SYM = np.array(list(".#EM"))
DIAG = ("jump", "R", "F", "G", "T1", "T2", "T3")


def load(call):
    folder = ROOT / "log" / "calls" / f"{int(call):03d}"
    t = dict(np.load(folder / "trace.npz"))
    r = json.loads((folder / "result.json").read_text())
    t["names"] = json.loads((ROOT / "work" / "calls.json").read_text()).get(str(int(call)), list(DIAG))
    return t, r


def feats(t, i):
    """Short text of the hidden units that are on at decision i (names of the network that played)."""
    h = t["hidden"][i]
    out = []
    for k, n in enumerate(t["names"]):
        v = float(h[k])
        if v > 0:
            n = n[1:] if n.startswith("d") else n
            out.append(n if abs(v - 1) < 1e-6 else f"{n}{v:.0f}")
    return " ".join(out)


def mario_pos(pic):
    ys, xs = np.nonzero(pic == 3)
    if len(ys) == 0:
        return None
    i = ys.argmax()
    return int(ys[i]), int(xs[i])


def show(t, idx, every=1, names=DIAG, top=0):
    """Print maps of the decisions idx side by side in groups."""
    idx = list(idx)[::every]
    per = 6
    for a in range(0, len(idx), per):
        grp = idx[a:a + per]
        heads = []
        for i in grp:
            heads.append(f"s{t['step'][i]} x{t['x_before'][i]} a{t['action'][i]}{'*' if t['random'][i] else ' '}")
        print("  ".join(f"{h:16s}" for h in heads))
        print("  ".join(f"{feats(t, i)[:16]:16s}" for i in grp))
        for row in range(top, 13):
            print("  ".join("".join(SYM[t["picture"][i][row]]) for i in grp))
        print()


def summary(t, r):
    print(f"score {r['score']} median {r['median']} best {r['max']} finished {r['finished_level']}")
    for e in r["episodes"]:
        m = t["episode"] == e["episode"]
        idx = np.nonzero(m)[0]
        last = idx[-1]
        p = mario_pos(t["picture"][last])
        nrand = int(t["random"][idx].sum())
        print(f"ep {e['episode']:2d} start {e['start_steps']:2d} len {e['length']:4d} max_x {e['max_x']:4d} {e['end']:10s} "
              f"last x {t['x_before'][last]:4d} mario {p} random {nrand}")


if __name__ == "__main__":
    t, r = load(sys.argv[1])
    if len(sys.argv) == 2:
        summary(t, r)
    elif sys.argv[2] == "ep":
        ep = int(sys.argv[3])
        n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
        k = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        idx = np.nonzero(t["episode"] == ep)[0][-n:]
        show(t, idx, k)
    elif sys.argv[2] == "at":
        ep, st = int(sys.argv[3]), int(sys.argv[4])
        n = int(sys.argv[5]) if len(sys.argv) > 5 else 12
        idx = np.nonzero((t["episode"] == ep) & (t["step"] >= st))[0][:n]
        show(t, idx)
