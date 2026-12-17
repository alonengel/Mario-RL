"""Robustness of cand_G1R (R+B push = P/2 * clip(pre122 - 18.5, 0, 2), P = 11.5) at the first Goomba.
Rows (calls 0-4, x 236-310, unique observations):
  TARGET   A-held ground rows where try3 holds A (F2 holds), incl. the landing frames
  TAKEOFF  can_jump rows where try3 presses A (take-offs, incl. take-offs from a landing frame)
  KHOLD    K1-K3 rows where try3 holds A
Probes (critic conventions): HUD swap (rows 0-11 from 3 random donors), '?'-block flash transplant (partners from other
games with identical cameras in all 4 frames; static pixels that differ, outside the HUD, Mario's boxes and the Goomba
area, are copied), scene shift +-1/3 column (rows >= 12). The camera is locked to Mario at the first Goomba (screen x
114-115), so +-1 column shifts are not realistic there and are not used.
For each row: pre122 range over the probe variants, and whether the candidate's decision (exact Q of try3 + the ramp
push, computed on the perturbed observation) releases A.
Usage: python work/analysis/landing/la18_g1r_probes.py"""
import numpy as np

from lalib import HERE, CALLS, load, obs_for, qh, load_weights, NETS, SH, HA, shift_cols

w3 = load_weights(NETS["try3"])
wc = load_weights(HERE / "cand_G1R.npz")
S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
rng = np.random.default_rng(21)
items = []
donors = []
for c in CALLS:
    d = load(c)
    q = d["Q3"].astype(np.float64)
    g = q.argmax(1)
    og = d["s_on_ground"].astype(bool)
    ahp = d["s_a_held_prev"]
    kset = S["set"][S["call"] == c]
    x = d["x_before"]
    rnd = d["random"]
    donors.append(obs_for(d["tr"], d["rows"][rng.choice(len(d["rows"]), 30, replace=False)]))
    for k in np.flatnonzero((x >= 236) & (x <= 310) & ~rnd):
        if og[k] and ahp[k] == 1 and HA[g[k]]:
            kind = "TARGET"
        elif d["s_can_jump"][k] and HA[g[k]]:
            kind = "TAKEOFF"
        elif kset[k] in (sid["K1"], sid["K2"], sid["K3"]) and HA[g[k]]:
            kind = "KHOLD"
        else:
            continue
        i = d["rows"][k]
        z = d["z_all"]
        if i < 3 or d["tr"]["episode"][i - 3] != d["tr"]["episode"][i]:
            continue
        cams = tuple(int(z["camera_x"][i - 3 + j]) for j in range(4))
        boxes = [(int(z["mario_row_bottom"][i - 3 + j]), float(z["mario_col_pred"][i - 3 + j])) for j in range(4)]
        o = obs_for(d["tr"], d["rows"][k:k + 1])[0]
        items.append(dict(c=c, ep=int(d["episode"][k]), st=int(d["step"][k]), x=int(x[k]), kind=kind, cams=cams, boxes=boxes,
                          o=o, p=float(d["pre3"][k, 122])))
donors = np.concatenate(donors)
uniq, seen = [], set()
for it in items:
    key = it["o"].tobytes()
    if key not in seen:
        seen.add(key)
        uniq.append(it)
print(f"unique rows: " + ", ".join(f"{k} {sum(1 for u in uniq if u['kind'] == k)}" for k in ("TARGET", "TAKEOFF", "KHOLD")))


def variants(a):
    out = {"orig": [a["o"]]}
    hv = []
    for _ in range(3):
        o2 = a["o"].copy()
        o2[:, :12, :] = donors[rng.integers(len(donors))][:, :12, :]
        hv.append(o2)
    out["hud"] = hv
    fl = []
    for b in uniq:
        if b is a or b["cams"] != a["cams"] or (b["c"], b["ep"]) == (a["c"], a["ep"]):
            continue
        m = np.abs(a["o"].astype(int) - b["o"].astype(int)) > 12
        m[:, :12, :] = False
        for j in range(4):
            for (bot, col) in (a["boxes"][j], b["boxes"][j]):
                c0, c1 = max(int(col) - 5, 0), min(int(col) + 6, 84)
                m[j, max(bot - 9, 0):min(bot + 3, 84), c0:c1] = False
        m[:, 60:, 60:] = False
        if not m.any():
            continue
        o2 = a["o"].copy()
        o2[m] = b["o"][m]
        fl.append(o2)
        if len(fl) >= 6:
            break
    out["flash"] = fl
    out["shift"] = [shift_cols(a["o"][None], s, keep_rows=12)[0] for s in (-1 / 3, 1 / 3)]
    return out


rows_out = []
stats = {k: {"n": 0, "rel_orig": 0, "rel_var": 0, "var": 0} for k in ("TARGET", "TAKEOFF", "KHOLD")}
for a in uniq:
    V = variants(a)
    allv = [o for v in V.values() for o in v]
    tags = [t for t, v in V.items() for _ in v]
    obs = np.stack(allv)
    q3, h3 = qh(w3, obs)
    qc, hc = qh(wc, obs)
    p122 = h3[:, 122]  # relu'd; use pre via the candidate units instead
    pre = None
    rel3 = ~HA[q3.argmax(1)]
    relc = ~HA[qc.argmax(1)]
    newrel = relc & ~rel3
    st = stats[a["kind"]]
    st["n"] += 1
    st["rel_orig"] += int(newrel[0])
    st["rel_var"] += int(newrel[1:].sum())
    st["var"] += len(newrel) - 1
    push = (qc[:, 3] - q3[:, 3])
    rng_txt = " ".join(f"{t}:{push[[i for i, tt in enumerate(tags) if tt == t]].min():.1f}-{push[[i for i, tt in enumerate(tags) if tt == t]].max():.1f}"
                       for t in V if len(V[t]))
    if a["kind"] == "TARGET" or newrel.any():
        rows_out.append(f"  {a['kind']:7s} c{a['c']} e{a['ep']} s{a['st']} x{a['x']} pre122 {a['p']:6.2f} | push ranges {rng_txt} | "
                        f"new release: orig {int(newrel[0])}, variants {int(newrel[1:].sum())}/{len(newrel) - 1}")
for k, st in stats.items():
    print(f"{k}: rows {st['n']}, released by the candidate on the original {st['rel_orig']}, on probe variants "
          f"{st['rel_var']}/{st['var']}")
print("\n".join(rows_out))
(HERE / "out_la18_g1r_probes.txt").write_text("\n".join(
    [f"{k}: rows {st['n']}, released on the original {st['rel_orig']}, on probe variants {st['rel_var']}/{st['var']}" for k, st in stats.items()]
    + rows_out), encoding="utf-8")
