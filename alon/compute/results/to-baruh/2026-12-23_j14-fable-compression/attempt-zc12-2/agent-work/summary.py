"""How many games of a call passed each hazard (from result.json only)."""
import json
import sys

MARKS = [(320, "Goomba 1"), (480, "pipe 1"), (650, "pipe 2"), (730, "Goomba 2 / wall of pipe 3"), (960, "pipes 3-4"),
         (1140, "pit 1"), (1440, "pit 2"), (1560, "Goombas 7/8"), (1720, "Koopa"), (1860, "Goombas 9/10"),
         (2100, "Goombas 11-14"), (2260, "stairs 1/2"), (2490, "stairs 3 + pit"), (2600, "stairs 4 / pipe 5 wall"),
         (2840, "Goombas 15/16"), (2900, "pipe 6"), (3050, "last stairs"), (3160, "flag")]
for call in sys.argv[1:]:
    res = json.load(open(f"log/calls/{int(call):03d}/result.json"))
    mx = [e["max_x"] for e in res["episodes"]]
    print(f"call {call}: score {res['score']} median {res['median']} finished {res['finished_level']}"
          f"  ends: {dict((k, sum(e['end'] == k for e in res['episodes'])) for k in ('died', 'flag', 'time_limit'))}")
    prev = len(mx)
    for x, name in MARKS:
        n = sum(m >= x for m in mx)
        print(f"   beyond x {x:4d} ({name:26s}): {n:2d}   lost here {prev - n}")
        prev = n
