"""One row per recorded approach to pipe 3 (calls 000-002): A timing relative to the landing in the gap.

Definitions (tracker heights h, surface s: pipe-2 top 48 px for 595 < x < 637, pipe-3 top 64 for 723 < x < 768):
  ground[i]  = |h - s| <= 6
  press[i]   = action i has A, action i-1 has not;   release[i] = the reverse
  jump[i]    = press[i] and (h[i]-s[i] <= 12) and max(h[i+1], h[i+2]) - h[i] >= 8   (a real take-off)
  L1         = first ground decision with 641 <= x <= 722 (first landing in the gap, or at the pipe-3 face)
  launch     = last ground decision before L1 (ground before pipe 2 or the top of pipe 2)
  flight     = decisions launch+1 .. L1-1
Columns: call ep | launch x (surface) | flight: presses/releases in the air, last A edge before L1 and its height |
  L1 x, A held at L1 | first jump J >= L1: x, J-L1, hold (#consecutive A decisions) | outcome.
python approach_table.py   (writes approaches.npz with one record per approach)
"""
import numpy as np

from common import HAS_A, ME, SHORT, load_call


def surface(x):
    s = np.zeros(len(x))
    s[(x > 595) & (x < 637)] = 48
    s[(x > 723) & (x < 768)] = 64
    return s


def analyse(c):
    d = load_call(c, feat=False)
    tr = np.load(ME / f"track{c:03d}.npz")
    ep, st, x, a, rnd = d["episode"], d["step"], d["x_before"].astype(int), d["action"], d["random"]
    h = tr["height"]
    s = surface(x)
    hs = h - s
    ground = np.isfinite(h) & (np.abs(hs) <= 6)
    A = HAS_A[a]
    recs = []
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        n = len(m)
        if x[m].max() < 641:
            continue
        pA = np.r_[False, A[m][:-1]]
        press = A[m] & ~pA
        rel = ~A[m] & pA
        hh = h[m]
        jump = np.zeros(n, bool)
        for k in range(n):
            if press[k] and np.isfinite(hh[k]) and hs[m[k]] <= 12:
                nxt = [hh[j] for j in (k + 1, k + 2) if j < n and np.isfinite(hh[j])]
                if nxt and max(nxt) - hh[k] >= 8:
                    jump[k] = True
        hold = np.zeros(n, int)
        for k in range(n - 1, -1, -1):
            if A[m][k]:
                hold[k] = 1 + (hold[k + 1] if k + 1 < n else 0)
        xs = x[m]
        cand = [k for k in range(n) if ground[m[k]] and 641 <= xs[k] <= 722]
        passed = np.flatnonzero(xs >= 770)
        kpass = passed[0] if len(passed) else None
        if not cand or (kpass is not None and kpass < cand[0]):
            # no landing in the gap before passing (flew over / died in the air)
            k_launch = max([k for k in range(n) if ground[m[k]] and xs[k] <= 640 and (kpass is None or k < kpass)] or [0])
            recs.append(dict(call=c, ep=int(e), L1=None, launch=int(k_launch), m=m, kpass=kpass, maxx=int(xs.max()),
                             press=press, rel=rel, jump=jump, hold=hold, pA=pA))
            continue
        L1 = cand[0]
        launch = max([k for k in range(L1) if ground[m[k]]] or [0])
        recs.append(dict(call=c, ep=int(e), L1=int(L1), launch=int(launch), m=m, kpass=kpass, maxx=int(xs.max()),
                         press=press, rel=rel, jump=jump, hold=hold, pA=pA))
    return d, h, s, recs


def describe(d, h, s, r):
    m, st, x, a, rnd = r["m"], d["step"], d["x_before"].astype(int), d["action"], d["random"]
    L1, la = r["L1"], r["launch"]
    out = dict(call=r["call"], ep=r["ep"], maxx=r["maxx"], passed=r["kpass"] is not None)
    out["launch_x"] = int(x[m[la]])
    out["launch_s"] = "p2top" if s[m[la]] == 48 else "ground"
    end = L1 if L1 is not None else (r["kpass"] if r["kpass"] is not None else len(m) - 1)
    fl = range(la + 1, end)
    out["air_press"] = [int(st[m[k]]) for k in fl if r["press"][k]]
    out["air_press_rand"] = [bool(rnd[m[k]]) for k in fl if r["press"][k]]
    out["air_rel"] = [int(st[m[k]]) for k in fl if r["rel"][k]]
    if L1 is None:
        out.update(L1_step=-1, L1_x=-1, A_at_L1=False, J_step=-1, J_x=-1, J_delay=-1, J_hold=-1)
        js = [k for k in range(la, len(m)) if r["jump"][k]]
        out["note"] = "no ground contact in gap"
        return out
    i1 = m[L1]
    out["L1_step"], out["L1_x"], out["A_at_L1"] = int(st[i1]), int(x[i1]), bool(r["pA"][L1])
    out["L1_act"] = SHORT[a[i1]] + ("*" if rnd[i1] else "")
    js = [k for k in range(L1, len(m)) if r["jump"][k] and (r["kpass"] is None or k < r["kpass"])]
    if js:
        J = js[0]
        out.update(J_step=int(st[m[J]]), J_x=int(x[m[J]]), J_delay=int(J - L1), J_hold=int(r["hold"][J]))
        # was the release before J random?
        kr = max([k for k in range(L1 - 1, J) if r["rel"][k]] or [-1])
        out["J_rel_random"] = bool(rnd[m[kr]]) if kr >= 0 else None
        out["J_rel_step"] = int(st[m[kr]]) if kr >= 0 else -1
    else:
        out.update(J_step=-1, J_x=-1, J_delay=-1, J_hold=-1, J_rel_random=None, J_rel_step=-1)
    return out


def main():
    rows = []
    for c in (0, 1, 2):
        d, h, s, recs = analyse(c)
        for r in recs:
            o = describe(d, h, s, r)
            rows.append(o)
    hdr = "call ep  maxx  res  launch      airPress(rand)          airRel      L1x  A@L1 actL1 | Jx   dly hold relRnd"
    print(hdr)
    for o in rows:
        ap = ",".join(f"{p}{'*' if rr else ''}" for p, rr in zip(o["air_press"], o["air_press_rand"]))
        ar = ",".join(str(v) for v in o["air_rel"])
        res = "PASS" if o["passed"] else "fail"
        if o["L1_x"] < 0:
            print(f"{o['call']:4d} {o['ep']:2d} {o['maxx']:5d} {res} {o['launch_s']:6s}{o['launch_x']:4d} "
                  f"{ap:22s} {ar:11s}  -- {o.get('note', '')}")
            continue
        rr = "" if o["J_rel_random"] is None else ("rnd" if o["J_rel_random"] else "net")
        print(f"{o['call']:4d} {o['ep']:2d} {o['maxx']:5d} {res} {o['launch_s']:6s}{o['launch_x']:4d} "
              f"{ap:22s} {ar:11s} {o['L1_x']:4d} {'held' if o['A_at_L1'] else 'free'} {o['L1_act']:5s} | "
              f"{o['J_x']:4d} {o['J_delay']:3d} {o['J_hold']:4d} {rr}")
    np.save(ME / "approaches.npy", np.array(rows, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
