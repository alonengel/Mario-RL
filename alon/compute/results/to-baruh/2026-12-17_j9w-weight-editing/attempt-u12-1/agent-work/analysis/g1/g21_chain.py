"""Counterfactual chain for a candidate network along each recorded game (offline; no playing).
Reference trajectory: call 1 = the step-1 network's own play (recorded actions). Call 0 was played by the base network,
so there the reference is valid only up to the first non-random decision where try1's greedy action differs from the
recorded one ('PREFIX END').
Walk the decisions with the candidate's greedy action (random rows keep the recorded action) and track the A button state
of both trajectories. A decision is physically identical to the reference when the direction/B buttons are the same and
the A difference cannot matter:
  * on the ground: neither trajectory starts a jump (a jump starts when A is pressed with A released in the previous
    decision). Ground = state-table on_ground or landing, or feet row 70-75 while not rising/falling (the detector loses
    Mario in front of the small hill at x 270-283, see g22_state_check.py);
  * falling (descending): A has no measurable effect on the fall (g18_fall_physics.py).
The first physical difference ends the chain; its type: NEW JUMP, JUMP REMOVED, HOLD CUT / HOLD ADDED (A differs while
rising or at the apex), MOVE (direction or B differs). Up to that point the recorded observations are exactly what the
candidate would see. For x < 330 the Goomba distance (round-1 object table, call 0 = call 1 there) is printed.
Usage: python work/analysis/g1/g21_chain.py FILE.npz [--calls 0,1] [--eps 0,7,...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "enemies"))
from g1lib import load_call_data, forward_q, try1, load_weights, ROOT, HA, SH  # noqa: E402
from enemylib import load_objs, ground_enemies  # noqa: E402

DIRB = {a: (a in (1, 2, 3, 4), a in (6, 7, 8, 9), a in (3, 4, 8, 9), a == 10, a == 11) for a in range(12)}
o, by_row = load_objs()
d0 = load_call_data(0)
pos0 = {(int(e), int(s)): k for k, (e, s) in enumerate(zip(d0["episode"], d0["step"]))}


def goomba(e, s, x):
    k = pos0.get((e, s))
    if k is None or x >= 330 or d0["x_before"][k] != x:
        return ""
    ge = ground_enemies(o, by_row, d0["rows"][k], x, lo=-40, hi=200)
    return (" goomba " + " ".join(f"{rr:+.0f}" for rr, _ in ge)) if ge else ""


def chain(d, q, e, call):
    idx = np.flatnonzero(d["episode"] == e)
    g_c = q.argmax(1)
    g_t = d["g1"]
    a_rec_prev = a_cf_prev = None
    for k in idx:
        r = int(d["action"][k])
        rnd = bool(d["random"][k])
        if call == 0 and not rnd and int(g_t[k]) != r:
            return k, "PREFIX END", r, int(g_t[k])
        c = r if rnd else int(g_c[k])
        if a_rec_prev is None:
            a_rec_prev = a_cf_prev = bool(d["a_held_prev"][k] == 1)
        ft = d["mario_row_bottom"][k]
        asc, desc = bool(d["ascending"][k]), bool(d["descending"][k])
        ground = bool(d["on_ground"][k] or d["landing"][k]) or (70 <= ft <= 75 and not asc and not desc)
        falling = desc and not ground
        ar, ac = bool(HA[r]), bool(HA[c])
        jump_rec = ground and ar and not a_rec_prev
        jump_cf = ground and ac and not a_cf_prev
        if DIRB[r] != DIRB[c]:
            return k, "MOVE", r, c
        if jump_rec != jump_cf:
            return k, ("NEW JUMP" if jump_cf else "JUMP REMOVED"), r, c
        if ar != ac and not ground and not falling:
            return k, ("HOLD ADDED" if ac else "HOLD CUT"), r, c
        a_rec_prev, a_cf_prev = ar, ac
    return None, "no divergence", None, None


if __name__ == "__main__":
    args = sys.argv[1:]
    calls, eps = [0, 1], list(range(30))
    if "--calls" in args:
        k = args.index("--calls"); calls = [int(c) for c in args[k + 1].split(",")]; args = args[:k] + args[k + 2:]
    if "--eps" in args:
        k = args.index("--eps"); eps = [int(c) for c in args[k + 1].split(",")]; args = args[:k] + args[k + 2:]
    p = Path(args[0]) if Path(args[0]).is_absolute() else ROOT / args[0]
    w = load_weights(p)
    for call in calls:
        d = d0 if call == 0 else load_call_data(call)
        q, _ = forward_q(w, d, try1())
        print(f"=== {p.name}, call {call}")
        for e in eps:
            k, kind, r, c = chain(d, q, e, call)
            mx = d["res"]["episodes"][e]["max_x"]
            if k is None:
                print(f"  ep {e:2d}: no divergence (max {mx})")
                continue
            x = d["x_before"][k]
            st = 'G' if d['on_ground'][k] else ('^' if d['ascending'][k] else ('v' if d['descending'][k] else '-'))
            lab = "recorded" if kind != "PREFIX END" else "base rec"
            lab2 = "cand" if kind != "PREFIX END" else "try1"
            print(f"  ep {e:2d}: s{d['step'][k]:4d} x{x:5d} {st}{d['mario_row_bottom'][k]:3d} {kind:12s} {lab} {SH[r]:3s} -> {lab2} {SH[c]:3s}"
                  f" | max {mx}{' (after max)' if x >= mx else ''}{goomba(int(e), int(d['step'][k]), int(x))}")
