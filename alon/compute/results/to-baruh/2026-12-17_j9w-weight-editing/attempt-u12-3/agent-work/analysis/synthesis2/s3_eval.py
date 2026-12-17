"""Task 3: offline effect of the round-2 candidate W9 edits and their combinations, on top of try1.
Exact float32 hidden (Linear 7 unchanged), reference = try1 argmax on the same recorded states. Regimes by try1 Qmax
(LOW <= 5, MID 5-50, HIGH > 50). A consequences use the recorded previous action as the A state.
For call 001 (the try1 games) it also reports each game's FIRST changed decision: the games are deterministic, so a
game is identical to call 001 up to that row and unknown after it. Critical rows: margin of the intended action class.
Usage: python -B s3_eval.py [NAME ...]   (default: all)"""
import sys
from collections import Counter

import numpy as np
from syn2 import HERE, HAS_A, SHORT, load, apply, a_cons, find

E = {
    "P1pit": [("9.weight", (4, 382), +1.00), ("9.weight", (7, 432), -0.15)],
    "P2pit": [("9.weight", (3, 432), +0.20)],
    "E137": [("9.weight", (4, 137), +0.10)],
    "E349": [("9.weight", (4, 349), +0.25)],
    "E322": [("9.weight", (4, 322), +0.17)],
}
COMBOS = {
    "P1pit+E137": ["P1pit", "E137"],
    "P1pit+E349": ["P1pit", "E349"],
    "P1pit+E137+E349": ["P1pit", "E137", "E349"],
    "P1pit+P2pit": ["P1pit", "P2pit"],
    "P1pit+E137+E322": ["P1pit", "E137", "E322"],
    "ALL5": ["P1pit", "P2pit", "E137", "E349", "E322"],
}
for k, v in COMBOS.items():
    E[k] = sum((E[n] for n in v), [])

# critical rows of call 001: (label, ep, x, pos, wanted) wanted = "A" (an A-action) or "noA"
CRIT = [
    ("pit1 e8 release", 8, 1081, None, "noA"), ("pit1 e8 press", 8, 1091, None, "RA*"),
    ("pit1 e16 release", 16, 1082, None, "noA"), ("pit1 e16 press", 16, 1093, None, "RA*"),
    ("pit1 e18 release", 18, 1085, None, "noA"), ("pit1 e18 press", 18, 1096, None, "RA*"),
    ("pit1 e6 L1", 6, 1085, None, "noA"), ("pit1 e6 L2", 6, 1096, None, "RA*"),
    ("pit1 e7 run-in", 7, 1039, None, "noA"), ("pit1 e7 next", 7, 1050, None, "A"),
    ("pit1 crosser take-off e3", 3, 1010, None, "A"), ("pit1 crosser take-off e4", 4, 1017, None, "A"),
    ("pit1 crosser take-off e9", 9, 1000, None, "A"), ("pit1 crosser take-off e10", 10, 1015, None, "A"),
    ("pit1 crosser take-off e12", 12, 1017, None, "A"), ("pit1 crosser take-off e24", 24, 1000, None, "A"),
    ("pit1 crosser take-off e26", 26, 1026, None, "A"), ("pit1 crosser hold2 e9", 9, 1012, None, "A"),
    ("pit1 crosser hold2 e24", 24, 1012, None, "A"), ("pit1 crosser landing release e3", 3, 987, None, "noA"),
    ("pit1 crosser landing release e12", 12, 993, None, "noA"),
    ("gpair e3 press", 3, 1491, 185, "RA*"), ("pit2 e3 (earlier press?)", 3, 1309, 169, "noA"),
    ("pipe4 e15 pos126", 15, None, 126, "RA*"), ("pipe4 e15 pos127", 15, None, 127, "RA*"),
    ("pipe4 e15 pos124", 15, None, 124, "RA*"), ("pipe4 e15 pos125", 15, None, 125, "RA*"),
    ("pit1 e16 x1101", 16, 1101, 136, "RA*"),
    ("G1 E2 release e0", 0, 271, 21, "noA"), ("G1 E2 release e7", 7, 265, 27, "noA"),
    ("G1 E2 release e8", 8, 275, 21, "noA"), ("G1 E2 release e11", 11, 258, 25, "noA"),
    ("G1 E2 release e16", 16, 259, 24, "noA"), ("G1 E2 release e27", 27, 274, 17, "noA"),
    ("G1 E2 press e16", 16, 270, 25, "A"),
    ("p3 cut e1 (hold)", 1, 675, 61, "A"), ("p3 cut e13 (hold)", 13, 678, 58, "A"), ("p3 cut e23 (hold)", 23, 678, 70, "A"),
    ("p3 survivor e10 release", 10, 666, 102, "noA"), ("p3 survivor e21 release", 21, 668, 85, "noA"),
    ("p3 survivor e20 release", 20, 685, 76, "noA"), ("p3 survivor e26 release", 26, 686, 117, "noA"),
    ("pit2 e26 landing", 26, None, 180, "noA"), ("pit2 e26 landing+1", 26, None, 181, "noA"),
    ("pit2 e4 landing", 4, None, 208, "noA"), ("pit2 e8 cut (hold)", 8, None, 176, "A"),
    ("gpair e10 cut (hold)", 10, None, 208, "A"), ("pipe4 e15 up-cut (hold)", 15, None, 118, "A"),
    ("bricks e9 dec2 (release)", 9, None, 119, "noA"),
]
out = []


def P(s=""):
    out.append(s)
    print(s)


def evaluate(name):
    W9, b9 = apply(E[name])
    P(f"\n######## {name}: " + ", ".join(f"{a}[{i[0]},{i[1]}] {dl:+.2f}" for a, i, dl in E[name]))
    res = {}
    for call in (0, 1):
        d = load(call)
        qn = d["h"] @ W9.T + b9
        an = qn.argmax(1)
        ao = d["a_ref"]
        ch = an != ao
        reg = d["reg"]
        cons = np.array([a_cons(pa, o, n) if c else "" for pa, o, n, c in zip(d["prevA"], ao, an, ch)])
        line = f"  call {call:03d}: changed {int(ch.sum())}/{len(ch)}  " + "  ".join(
            f"{g} {int((ch & (reg == g)).sum())}/{int((reg == g).sum())}" for g in ("LOW", "MID", "HIGH"))
        P(line)
        for g in ("HIGH", "MID", "LOW"):
            c = Counter(cons[ch & (reg == g)])
            P(f"     {g:4s} A-consequences: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])))
        zc = Counter(d["zone"][ch & (reg == "HIGH")])
        P("     HIGH changes by zone: " + ", ".join(f"{k} {v}" for k, v in sorted(zc.items(), key=lambda kv: -kv[1])))
        zc = Counter(d["zone"][ch & (reg == "MID")])
        P("     MID changes by zone: " + ", ".join(f"{k} {v}" for k, v in sorted(zc.items(), key=lambda kv: -kv[1])))
        tr = Counter(f"{reg[j]} {SHORT[ao[j]]}->{SHORT[an[j]]}" for j in np.flatnonzero(ch))
        P("     top transitions: " + ", ".join(f"{k} {v}" for k, v in tr.most_common(8)))
        res[call] = (an, ch, cons, qn)
    # first divergence per call-001 game
    d = load(1)
    an, ch, cons, qn = res[1]
    P("  call-001 first changed POLICY decision per game (random-action rows skipped: the forced random action is "
      "played whatever the argmax; games unchanged up to their death are omitted):")
    firsts = []
    for e in range(30):
        js = np.flatnonzero((d["ep"] == e) & ch & ~d["rnd"])
        if len(js) == 0:
            continue
        j = js[0]
        firsts.append((e, j))
        gap = d["q_ref"][j, d["a_ref"][j]] - d["q_ref"][j, an[j]]
        P(f"     ep {e:2d} (max x {d['maxx'][e]:4d}): pos {d['pos'][j]:3d} x {d['x'][j]:4d} {d['zone'][j]:9s} "
          f"{d['reg'][j]:4s} ph {'GUDA?'[d['ph'][j]]} {SHORT[d['a_ref'][j]]:>3s}->{SHORT[an[j]]:<3s} gap {gap:5.2f} "
          f"[{cons[j]}] rnd-row {int(d['rnd'][j])}")
    zc = Counter(d["zone"][j] for _, j in firsts)
    P(f"  games changed: {len(firsts)}; first change by zone: " + ", ".join(f"{k} {v}" for k, v in zc.items()))
    # critical rows
    P("  critical rows (call 001): new argmax, margin of the wanted class (>0 = wanted class wins), [try1 argmax]")
    for lab, e, x, pos, want in CRIT:
        try:
            j = find(d, e, x, pos)
        except AssertionError:
            P(f"     {lab:34s} not found")
            continue
        if isinstance(j, list):
            j = j[0]
        q = qn[j]
        sel = {"A": HAS_A, "noA": ~HAS_A, "RA*": np.isin(np.arange(12), [2, 4])}[want]
        marg = q[sel].max() - q[~sel].max()
        ok = bool(sel[an[j]])
        P(f"     {lab:34s} ep {e:2d} pos {d['pos'][j]:3d} x {d['x'][j]:4d}: {SHORT[an[j]]:>3s} "
          f"[{SHORT[d['a_ref'][j]]:>3s}] want {want:3s} margin {marg:+6.2f} {'ok' if ok else 'NO'}"
          f"{'  (changed)' if ch[j] else ''}")
    return res


if __name__ == "__main__":
    names = sys.argv[1:] or list(E)
    for nm in names:
        evaluate(nm)
    tag = "all" if not sys.argv[1:] else "_".join(sys.argv[1:])
    (HERE / f"s3_eval_{tag}.txt").write_text("\n".join(out), encoding="utf-8")
