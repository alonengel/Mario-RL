"""Compare per-episode results of two calls: python compare.py CALL_A CALL_B"""
import json
import sys

ZONES = [(0, 330, "goomba1"), (330, 600, "pipe1-2"), (600, 724, "pipe3/goomba2"), (724, 900, "pipe4/goombas3-4"),
         (900, 1140, "pit1"), (1140, 1300, "platform goombas"), (1300, 1460, "pit2"), (1460, 1700, "goombas 1550"),
         (1700, 9999, "far")]


def zone(x):
    return next(n for a, b, n in ZONES if a <= x < b)


A = json.load(open(f"log/calls/{sys.argv[1]}/result.json"))
B = json.load(open(f"log/calls/{sys.argv[2]}/result.json"))
print(f"{sys.argv[1]}: score {A['score']}  {sys.argv[2]}: score {B['score']}")
for ra, rb in zip(A["episodes"], B["episodes"]):
    print(f"ep {ra['episode']:2d}: {ra['max_x']:5d} {ra['end'][:4]:4s} ({zone(ra['max_x']):17s}) -> {rb['max_x']:5d} {rb['end'][:4]:4s} ({zone(rb['max_x'])})")
for name, R in ((sys.argv[1], A), (sys.argv[2], B)):
    c = {}
    for r in R["episodes"]:
        c[zone(r["max_x"])] = c.get(zone(r["max_x"]), 0) + 1
    print(name, "end zones:", c)
