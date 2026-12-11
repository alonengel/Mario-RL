"""Summarize a scoring call: python work/summ.py NNN"""
import sys, json, numpy as np
call = sys.argv[1]
res = json.load(open(f"log/calls/{call}/result.json"))
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
for r in res["episodes"]:
    m = ep == r["episode"]
    qq = q[m]; dd = qq[:,1]-qq[:,0]
    xs = x[m]
    # last x and the last decisions
    last = np.where(m)[0][-12:]
    s = " ".join(f"{int(x[i])}:{'J' if act[i] else '.'}{'*' if rnd[i] else ''}" for i in last)
    print(f"ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']:10s} jumpfrac {act[m].mean():.2f} | {s}")
