"""Per game (both calls): the first recorded decision whose greedy action the candidate changes (exact cached replay),
its x and the A state change, compared with the game's max x. A first change after the max-x point cannot alter the
score of that recorded game; one before it makes the game play out differently from there on.
Note: a recorded decision that was random is replaced by the random action in the real game, so changes at random rows
do not matter; they are skipped.
Usage: python first_change.py CAND"""
import sys
import numpy as np
from pitlib import load, SHORT, HOLDS_A, HERE
import cands

spec = cands.CANDS[sys.argv[1]]
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, Q0 = c["rows"], c["Q"].astype(np.float64)
    Q1 = cands.q_new(Q0, c["pre"], spec)
    g0, g1 = Q0.argmax(1), Q1.argmax(1)
    print(f"=== call {call} (score {res['score']})")
    for r in res["episodes"]:
        e = r["episode"]
        m = np.flatnonzero((tr["episode"][rows] == e) & (g0 != g1) & ~tr["random"][rows])
        if not len(m):
            continue
        p = m[0]
        i = rows[p]
        kind = "A->nonA" if HOLDS_A[g0[p]] and not HOLDS_A[g1[p]] else ("nonA->A" if not HOLDS_A[g0[p]] and HOLDS_A[g1[p]] else "same A")
        print(f"  ep {e:2d} max x {r['max_x']:4d} ({r['end']}): first change s{tr['step'][i]} x {tr['x_before'][i]} "
              f"{SHORT[g0[p]]}->{SHORT[g1[p]]} ({kind}); changes in this game: {len(m)}")
