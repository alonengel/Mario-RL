"""Per-game story of a scoring call: where A was newly pressed, how high/far each jump went, where Mario stood still."""
import sys, json, numpy as np
sys.path.insert(0, "work")
from util import *
from track import locate
from scroll import scroll_of

call = int(sys.argv[1])
eps = [int(a) for a in sys.argv[2:]]
t = load_trace(call)
try:
    loc = np.load(f"work/loc{call:03d}.npy"); s = np.load(f"work/s{call:03d}.npy")
except FileNotFoundError:
    loc = locate(t["picture"], t["episode"]); np.save(f"work/loc{call:03d}.npy", loc)
    s = scroll_of(t, loc); np.save(f"work/s{call:03d}.npy", s)
res = json.load(open(f"log/calls/{call:03d}/result.json"))
ep, x, st, act, rnd = t["episode"], t["x_before"], t["step"], t["action"], t["random"]
h = (72 - loc[:, 0]) * 240 / 84
A = np.isin(act, (2, 4, 5, 7, 9))
print("score", res["score"], "median", res["median"], "max", res["max"], "finished", res["finished_level"])
print("max x per game:", sorted(r["max_x"] for r in res["episodes"]))
for e in (eps or range(len(res["episodes"]))):
    m = np.flatnonzero(ep == e)
    r = res["episodes"][e]
    print(f"\n=== game {e}: start_steps {r['start_steps']} length {r['length']} max_x {r['max_x']} {r['end']} | x-s at end {x[m[-1]] - s[m[-1]]:.0f}")
    j = 0
    while j < len(m):
        i = m[j]
        newA = A[i] and (j == 0 or not A[m[j - 1]])
        if newA:
            k = j
            while k + 1 < len(m) and A[m[k + 1]]:
                k += 1
            seg = m[j:min(j + 16, len(m))]
            print(f"  press step {st[i]:4d} x {x[i]:5d} s {s[i]:6.0f} lag {x[i]-s[i]:4.0f} held {k - j + 1:3d}{' (random)' if rnd[i] else ''} | h: {h[seg].round().astype(int).tolist()} | x: {x[seg].tolist()}")
        j += 1
    # standing still
    still = np.flatnonzero(np.diff(x[m]) == 0)
    if len(still):
        runs, a = [], still[0]
        for u, v in zip(still[:-1], still[1:]):
            if v != u + 1:
                runs.append((a, u)); a = v
        runs.append((a, still[-1]))
        print("  stood still:", [(int(x[m[a]]), int(b - a + 2)) for a, b in runs if b - a + 2 >= 3], "(x, decisions)")
    rr = m[rnd[m]]
    print("  random actions (step:x:action):", [f"{st[i]}:{x[i]}:{act[i]}" for i in rr][:40])
    tail = m[-8:]
    print("  last decisions x:", x[tail].tolist(), "h:", h[tail].round().astype(int).tolist(), "act:", act[tail].tolist())
