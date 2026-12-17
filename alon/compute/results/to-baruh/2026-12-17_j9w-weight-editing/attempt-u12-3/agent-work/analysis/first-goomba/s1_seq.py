"""Step 1: compact decision sequences for all 30 episodes from x~150 until x>340 or death."""
from fg import *  # noqa

t, res, w = load_all()
ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
info = {r["episode"]: r for r in res["episodes"]}
for e in range(30):
    r = ep_rows(t, e)
    xs = x[r]
    # first index with x>=150 (minus 2 for context), last index: first with x>340 or episode end
    i0 = int(np.argmax(xs >= 150))
    i0 = max(0, i0 - 1)
    over = np.flatnonzero(xs > 340)
    i1 = int(over[0]) + 1 if len(over) else len(r)
    R = info[e]
    tag = "DEATH" if (R["max_x"] < 340) else "surv "
    print(f"ep {e:2d} {tag} start {R['start_steps']:2d} max_x {R['max_x']:4d} end {R['end']} n={len(r)} "
          f"rows pos {i0}-{i1 - 1}")
    out = []
    for p in range(i0, i1):
        i = r[p]
        out.append(f"{p}:{x[i]}:{SHORT[a[i]]}{'*' if rnd[i] else ''}:{q[i].max():.0f}")
    for k in range(0, len(out), 10):
        print("   " + "  ".join(out[k:k + 10]))
