"""Compact cross-edit summary (offline; no fitting, no search). For each candidate in s3_eval.E:
 - MID+HIGH changed rows by phase x A-consequence (recorded previous action = A state), with a heuristic verdict:
   ground: release added = good, release removed = bad; rising: release added (cut) = bad, release removed (longer
   hold) = good, press added (air press) = bad; descending: release added = good, release removed / press added = bad;
   everything else unclear. (Heuristic from the A-trap evidence of rounds 1-2; the brick-zone hop is a known exception.)
 - call-001 games whose first POLICY decision changes (non-random rows), and their current max x.
 - a pure re-roll null model: each re-rolled game's new max x ~ the call-001 outcome distribution of games that got past
   the x of its first change. Gives the expected change and SD of the 30-game score from re-rolling alone.
Writes s5_summary.txt."""
import numpy as np
from syn2 import HERE, HAS_A, load, apply, a_cons
from s3_eval import E

GOOD = {("G", "release added"), ("U", "release removed"), ("U", "press removed"), ("D", "release added"),
        ("D", "press removed")}
BAD = {("G", "release removed"), ("U", "release added"), ("U", "press added"), ("D", "release removed"),
       ("D", "press added")}
PHN = "GUDA?"
out = []


def P(s=""):
    out.append(s)
    print(s)


d1 = load(1)
maxx = np.array([d1["maxx"][e] for e in range(30)])
P(f"call-001 max x: mean {maxx.mean():.1f}, SD {maxx.std(ddof=1):.1f}")
names = ["P1pit", "E137", "E349", "E322", "P2pit", "P1pit+E137", "P1pit+E349", "P1pit+E137+E349", "P1pit+P2pit", "ALL5"]
P("\nedit               | c001 L/M/H changed | c000 L/M/H changed | MID+HIGH heuristic good/bad/unclear (c001; c000) | "
  "games re-rolled | null-model dScore mean +- SD")
for nm in names:
    W9, b9 = apply(E[nm])
    row = f"{nm:18s} |"
    verdict = {}
    for call in (1, 0):
        d = load(call)
        qn = d["h"] @ W9.T + b9
        an = qn.argmax(1)
        ch = an != d["a_ref"]
        reg = d["reg"]
        row += " " + "/".join(str(int((ch & (reg == g)).sum())) for g in ("LOW", "MID", "HIGH")) + " " * 9 + "|"
        g = b = u = 0
        detail = {}
        for j in np.flatnonzero(ch & (reg != "LOW")):
            ph = PHN[d["ph"][j]] if d["ph"][j] < 5 else "?"
            c = a_cons(d["prevA"][j], d["a_ref"][j], an[j])
            key = (ph, c)
            detail[key] = detail.get(key, 0) + 1
            if key in GOOD:
                g += 1
            elif key in BAD:
                b += 1
            else:
                u += 1
        verdict[call] = (g, b, u, detail)
    row += f" {verdict[1][0]}/{verdict[1][1]}/{verdict[1][2]} ; {verdict[0][0]}/{verdict[0][1]}/{verdict[0][2]}".ljust(48) + "|"
    # re-rolled games and null model
    d = d1
    qn = d["h"] @ W9.T + b9
    an = qn.argmax(1)
    ch = (an != d["a_ref"]) & ~d["rnd"]
    mu, var, nre = 0.0, 0.0, 0
    for e in range(30):
        js = np.flatnonzero((d["ep"] == e) & ch)
        if len(js) == 0:
            continue
        xf = d["x"][js[0]]
        pool = maxx[maxx > xf]
        if len(pool) < 3:
            pool = maxx[maxx >= xf - 50]
        nre += 1
        mu += pool.mean() - maxx[e]
        var += pool.var(ddof=1)
    row += f" {nre:2d}              | {mu / 30:+6.1f} +- {np.sqrt(var) / 30:5.1f}"
    P(row)
    det = verdict[1][3]
    P("     c001 MID+HIGH by phase/consequence: " + ", ".join(
        f"{k[0]}:{k[1]} {v}" for k, v in sorted(det.items(), key=lambda kv: -kv[1])))
(HERE / "s5_summary.txt").write_text("\n".join(out), encoding="utf-8")
