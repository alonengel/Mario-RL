import sys, json
a, b = sys.argv[1], sys.argv[2]
ra = json.load(open(f"log/calls/{a}/result.json")); rb = json.load(open(f"log/calls/{b}/result.json"))
print(f"call {a}: {ra['score']}  ->  call {b}: {rb['score']}")
up = down = 0
for ea, eb in zip(ra["episodes"], rb["episodes"]):
    d = eb["max_x"] - ea["max_x"]
    if d: print(f"  ep{ea['episode']:2d}: {ea['max_x']:4d} {ea['end'][:4]} -> {eb['max_x']:4d} {eb['end'][:4]}  ({d:+d})")
    up += d > 0; down += d < 0
print(f"  better {up}, worse {down}, same {30-up-down}")
