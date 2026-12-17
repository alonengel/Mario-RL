"""Label every landing (touchdown) of calls 0-4 from the state tables, with the step-3 network's (try3) decisions.

Touchdown row i: the state table's `landing` flag, or on_ground[i] after an airborne row (same episode, step - 1) where
one of the two previous rows was descending. One event per touchdown (a landing flag on the row after a touchdown row
is merged into it).
For each event:
  A state before: a_held_prev (the last falling decision held A) -> class AH (A-held landing) or AR (A released)
  try3 greedy and a_pref (= best A action Q - best non-A action Q) at the last falling decision (p), the landing (i) and
  the next decision (i+1); the recorded actions; recorded jump starts at i, i+1, i+2
  RB_need: Q3[greedy] - Q3[R+B] at the landing (push on R+B needed to make the landing a release with R+B)
  outcome: ep end (died / time / flag), decisions from the landing to the end, max x
Classes:
  F2: AH landing where try3 holds A at the landing (no jump can start at i+1 unless A is released at i)
      F2w: ... and try3 wants A at i+1 too (a_pref3[i+1] > 0) -> a release at i would turn i+1 into a take-off
  LFT: AR landing where try3 presses A at the landing = a take-off from the landing frame (a release unit would delay it)
  AR-: AR landing, try3 does not press at i
  AH-: AH landing where try3 releases at i already
Writes events.npz (all columns) and out_la02_landings.txt.
Usage: python work/analysis/landing/la02_landings.py"""
import numpy as np

from lalib import HERE, load, SH, HA, ZNAMES, CALLS

out = open(HERE / "out_la02_landings.txt", "w", encoding="utf-8")


def P(*a):
    s = " ".join(str(v) for v in a)
    print(s)
    out.write(s + "\n")


EV = {k: [] for k in ("call", "trace_row", "k", "ep", "step", "x", "zone", "ft", "ft_prev", "dy", "landing_flag",
                      "ahp", "a_run", "g3_p", "ap3_p", "g3_i", "ap3_i", "g3_n", "ap3_n", "rec_i", "rec_n", "rnd_i",
                      "rnd_n", "js_i", "js_n", "js_n2", "rb_need", "end", "to_end", "ep_max", "x_end", "k_n", "k_p",
                      "reliable", "screen_x", "cam")}
for call in CALLS:
    d = load(call)
    z = d["z_all"]
    tr = d["tr"]
    n_all = len(tr["episode"])
    vk = np.full(n_all, -1)
    vk[d["rows"]] = np.arange(len(d["rows"]))
    ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
    og, air, desc = z["on_ground"].astype(bool), z["airborne"].astype(bool), z["descending"].astype(bool)
    lf = z["landing"].astype(bool)
    prev = np.full(n_all, -1)
    for i in range(1, n_all):
        if ep[i - 1] == ep[i] and st[i - 1] == st[i] - 1:
            prev[i] = i - 1
    nxt = np.full(n_all, -1)
    nxt[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    td = np.zeros(n_all, bool)
    for i in range(n_all):
        p = prev[i]
        if p < 0:
            continue
        if lf[i]:
            td[i] = True
        elif og[i] and air[p]:
            pp = prev[p]
            if desc[p] or (pp >= 0 and desc[pp]):
                td[i] = True
    # merge: a touchdown directly after a touchdown row (landing flag on two consecutive rows) -> keep the first
    for i in range(n_all):
        if td[i] and prev[i] >= 0 and td[prev[i]]:
            td[i] = False
    Q3 = d["Q3"].astype(np.float64)
    ap3 = Q3[:, HA].max(1) - Q3[:, ~HA].max(1)
    g3 = Q3.argmax(1)
    res = d["res"]
    lens = {r["episode"]: r["length"] for r in res["episodes"]}
    ends = {r["episode"]: r["end"] for r in res["episodes"]}
    mx = {r["episode"]: r["max_x"] for r in res["episodes"]}
    lastx = {}
    for e in np.unique(ep):
        lastx[e] = xb[np.flatnonzero(ep == e)[-1]]
    for i in np.flatnonzero(td):
        k = vk[i]
        p, nn = prev[i], nxt[i]
        n2 = nxt[nn] if nn >= 0 else -1
        kp = vk[p] if p >= 0 else -1
        kn = vk[nn] if nn >= 0 else -1
        EV["call"].append(call)
        EV["trace_row"].append(i)
        EV["k"].append(k)
        EV["k_n"].append(kn)
        EV["k_p"].append(kp)
        EV["ep"].append(ep[i])
        EV["step"].append(st[i])
        EV["x"].append(xb[i])
        EV["zone"].append(d["zone"][k] if k >= 0 else -1)
        EV["ft"].append(z["mario_row_bottom"][i])
        EV["ft_prev"].append(z["mario_row_bottom"][p])
        EV["dy"].append(z["dy"][i])
        EV["landing_flag"].append(lf[i])
        EV["ahp"].append(z["a_held_prev"][i])
        EV["a_run"].append(z["a_run"][i])
        EV["g3_p"].append(g3[kp] if kp >= 0 else -1)
        EV["ap3_p"].append(ap3[kp] if kp >= 0 else np.nan)
        EV["g3_i"].append(g3[k] if k >= 0 else -1)
        EV["ap3_i"].append(ap3[k] if k >= 0 else np.nan)
        EV["g3_n"].append(g3[kn] if kn >= 0 else -1)
        EV["ap3_n"].append(ap3[kn] if kn >= 0 else np.nan)
        EV["rec_i"].append(tr["action"][i])
        EV["rec_n"].append(tr["action"][nn] if nn >= 0 else -1)
        EV["rnd_i"].append(tr["random"][i])
        EV["rnd_n"].append(tr["random"][nn] if nn >= 0 else False)
        EV["js_i"].append(z["jump_start"][i])
        EV["js_n"].append(z["jump_start"][nn] if nn >= 0 else False)
        EV["js_n2"].append(z["jump_start"][n2] if n2 >= 0 else False)
        EV["rb_need"].append(Q3[k].max() - Q3[k, 3] if k >= 0 else np.nan)
        EV["end"].append(ends[ep[i]])
        EV["to_end"].append(lens[ep[i]] - st[i])
        EV["ep_max"].append(mx[ep[i]])
        EV["x_end"].append(lastx[ep[i]])
        EV["reliable"].append(z["mario_reliable"][i])
        EV["screen_x"].append(z["mario_screen_x"][i])
        EV["cam"].append(z["camera_x"][i])
E = {k: np.array(v) for k, v in EV.items()}
n = len(E["call"])
valid = (E["k"] >= 0) & (E["k_n"] >= 0)
ah = E["ahp"] == 1
ar = E["ahp"] == 0
hA_i = np.where(E["g3_i"] >= 0, HA[np.maximum(E["g3_i"], 0)], False)
hA_n = np.where(E["g3_n"] >= 0, HA[np.maximum(E["g3_n"], 0)], False)
cls = np.full(n, "?", dtype=object)
cls[valid & ah & hA_i & (E["ap3_n"] > 0)] = "F2w"
cls[valid & ah & hA_i & ~(E["ap3_n"] > 0)] = "F2n"
cls[valid & ah & ~hA_i] = "AH-"
cls[valid & ar & hA_i] = "LFT"
cls[valid & ar & ~hA_i] = "AR-"
E["cls"] = cls.astype(str)
np.savez_compressed(HERE / "events.npz", **E)

P(f"touchdown events, calls 0-4: {n} ({valid.sum()} with valid observations at the landing and the next decision)")
P("classes (try3 decisions on the recorded observations):")
P("  F2w = A-held landing, try3 holds A at the landing and wants A at the next decision (a release at the landing would")
P("        turn the next decision into a take-off);  F2n = A-held landing, try3 holds A, no A wanted next;")
P("  AH- = A-held landing, try3 releases already;  LFT = A released before, try3 presses A at the landing (take-off from")
P("        the landing frame);  AR- = A released before, try3 does not press.")
P("\ncounts by call and class:")
P("call   n  " + " ".join(f"{c:>5s}" for c in ("F2w", "F2n", "AH-", "LFT", "AR-", "?")))
for call in CALLS:
    m = E["call"] == call
    P(f"{call:4d} {m.sum():4d} " + " ".join(f"{(m & (cls == c)).sum():5d}" for c in ("F2w", "F2n", "AH-", "LFT", "AR-", "?")))
P("\ncounts by zone (all calls):")
P("zone      n  " + " ".join(f"{c:>5s}" for c in ("F2w", "F2n", "AH-", "LFT", "AR-")) + "   ap3_i median F2w | LFT")
for zi, zn in enumerate(ZNAMES):
    m = E["zone"] == zi
    if not m.any():
        continue
    a = E["ap3_i"][m & (cls == "F2w")]
    b = E["ap3_i"][m & (cls == "LFT")]
    P(f"{zn:8s} {m.sum():4d} " + " ".join(f"{(m & (cls == c)).sum():5d}" for c in ("F2w", "F2n", "AH-", "LFT", "AR-"))
      + f"   {np.median(a) if len(a) else np.nan:6.2f} | {np.median(b) if len(b) else np.nan:6.2f}")

P("\nA-preference of try3 at the landing (a_pref3_i): quantiles by class")
for c in ("F2w", "F2n", "AH-", "LFT", "AR-"):
    v = E["ap3_i"][cls == c]
    if len(v):
        P(f"  {c}: n {len(v):4d}  q10 {np.quantile(v, .1):6.2f} q25 {np.quantile(v, .25):6.2f} median {np.median(v):6.2f} "
          f"q75 {np.quantile(v, .75):6.2f} q90 {np.quantile(v, .9):6.2f}")
P("\nRB_need (push on R+B to make the landing a release with R+B; 0 if R+B is already greedy): quantiles by class")
for c in ("F2w", "F2n", "LFT"):
    v = E["rb_need"][cls == c]
    if len(v):
        P(f"  {c}: n {len(v):4d}  q10 {np.quantile(v, .1):6.2f} q25 {np.quantile(v, .25):6.2f} median {np.median(v):6.2f} "
          f"q75 {np.quantile(v, .75):6.2f} q90 {np.quantile(v, .9):6.2f} max {v.max():6.2f}")

P("\n==== call 4 (step 3's own play), every touchdown ====")
P("ep  step     x zone     ft(prev) dy  cls  ahp run | p: g3 ap3 | i: g3 ap3 rec | n: g3 ap3 rec | js i/n/n2 | RBneed | end")
m4 = np.flatnonzero(E["call"] == 4)
for j in m4:
    def g(a):
        return SH[a] if a >= 0 else "?"
    P(f"{E['ep'][j]:2d} {E['step'][j]:5d} {E['x'][j]:5d} {ZNAMES[E['zone'][j]] if E['zone'][j] >= 0 else '?':8s} "
      f"{E['ft'][j]:3d}({E['ft_prev'][j]:3d}) {E['dy'][j]:4.0f} {E['cls'][j]:4s} {E['ahp'][j]:2d} {E['a_run'][j]:3d} | "
      f"{g(E['g3_p'][j]):>3s} {E['ap3_p'][j]:6.2f} | {g(E['g3_i'][j]):>3s} {E['ap3_i'][j]:6.2f} {g(E['rec_i'][j]):>3s}"
      f"{'*' if E['rnd_i'][j] else ' '} | {g(E['g3_n'][j]):>3s} {E['ap3_n'][j]:6.2f} {g(E['rec_n'][j]):>3s}"
      f"{'*' if E['rnd_n'][j] else ' '} | {int(E['js_i'][j])}/{int(E['js_n'][j])}/{int(E['js_n2'][j])} | "
      f"{E['rb_need'][j]:5.2f} | {E['end'][j]}{'@' + str(E['to_end'][j]) if E['to_end'][j] <= 12 else ''}")
out.close()
