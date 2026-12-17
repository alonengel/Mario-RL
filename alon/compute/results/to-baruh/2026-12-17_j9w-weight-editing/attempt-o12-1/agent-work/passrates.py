import json, sys
gates = [("goomba1 (pass 330)", 0, 330), ("pipe2+goomba2+pipe3 (reach 600 -> pass 724)", 600, 724), ("pipe4 zone (reach 760 -> pass 920)", 760, 920),
         ("pit1 (reach 1000 -> pass 1140)", 1000, 1140), ("pit2 (reach 1300 -> pass 1440)", 1300, 1440), ("1440-1600 (reach 1440 -> pass 1600)", 1440, 1600),
         ("1600+ (reach 1600 -> pass 1900)", 1600, 1900)]
for call in sys.argv[1:]:
    r = json.load(open(f"log/calls/{call}/result.json"))
    mx = [e["max_x"] for e in r["episodes"]]
    out = []
    for name, reach, pas in gates:
        n = sum(m >= reach for m in mx); p = sum(m >= pas for m in mx)
        out.append(f"{p}/{n}")
    tl = sum(e["end"] == "time_limit" for e in r["episodes"])
    print(f"call {call} score {r['score']:7.1f} | " + " | ".join(f"{g[0].split(' ')[0]} {o}" for g, o in zip(gates, out)) + f" | time-limit {tl}")
