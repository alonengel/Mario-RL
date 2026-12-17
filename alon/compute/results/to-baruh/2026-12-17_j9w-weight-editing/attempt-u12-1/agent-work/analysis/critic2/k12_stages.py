"""Stage table per call: for each obstacle stage, the games that reached it and the games that died there (by max x),
and the paired comparison of two calls (same games): rescued / lost / both died / both passed per stage.
Stages (death x ranges): G1 < 340, run-up/pipes 1-2/gap 2-3 340-736, gap 3-4 + pipe 4 736-944, pit 1 944-1140,
block group 1140-1290, pit 2 1290-1440, post-pit-2 pair 1440-1560, Koopa 1560-1700, x-1800 pair 1700-1850, beyond.
Usage: python work/analysis/critic2/k12_stages.py [CALL_A CALL_B]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STAGES = [("G1", 0, 340), ("pipes1-2/gap2-3", 340, 736), ("gap3-4/pipe4", 736, 944), ("pit1", 944, 1140),
          ("block group", 1140, 1290), ("pit2", 1290, 1440), ("post-pit-2 pair", 1440, 1560), ("Koopa", 1560, 1700),
          ("x1800 pair", 1700, 1850), ("beyond", 1850, 99999)]


def maxx(call):
    r = json.loads((ROOT / "log" / "calls" / f"{call:03d}" / "result.json").read_text(encoding="utf-8"))
    return [e["max_x"] for e in r["episodes"]], r["score"]


def stage_of(x):
    for k, (_, lo, hi) in enumerate(STAGES):
        if lo <= x < hi:
            return k
    return len(STAGES) - 1


calls = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
for c in calls:
    mx, sc = maxx(c)
    st = [stage_of(x) for x in mx]
    print(f"\ncall {c} (score {sc}):")
    for k, (nm, lo, hi) in enumerate(STAGES):
        reached = [e for e in range(30) if st[e] >= k]
        died = [e for e in range(30) if st[e] == k]
        if reached:
            print(f"   {nm:16s} reached {len(reached):2d}, died {len(died):2d} {died}")
if len(calls) == 2:
    a, b = calls
    ma, _ = maxx(a)
    mb, _ = maxx(b)
    sa, sb = [stage_of(x) for x in ma], [stage_of(x) for x in mb]
    print(f"\npaired, call {a} -> call {b}:")
    for k, (nm, lo, hi) in enumerate(STAGES):
        both = [e for e in range(30) if sa[e] >= k and sb[e] >= k]
        resc = [e for e in both if sa[e] == k and sb[e] > k]
        lost = [e for e in both if sa[e] > k and sb[e] == k]
        bd = [e for e in both if sa[e] == k and sb[e] == k]
        only_a = [e for e in range(30) if sa[e] >= k > sb[e]]
        only_b = [e for e in range(30) if sb[e] >= k > sa[e]]
        if both or only_a or only_b:
            print(f"   {nm:16s} reached in both {len(both):2d}: rescued {resc}, lost {lost}, died in both {bd}; "
                  f"reached only in call {a}: {only_a}, only in call {b}: {only_b}")
