"""Offline evaluator for hand-specified W9/b9 edits ON TOP OF step 1 (work/try1.npz), on the recorded states of calls
000 and 001 (exact float32 hidden; W7 unchanged). Reference = try1's argmax on the same rows (for call 001 this is the
recorded choice). Reports: changed rows by regime (LOW Qmax<=5 / MID 5-50 / HIGH >50, Qmax of try1 on that row),
A-button consequences with the recorded previous action as the A state, split by phase of the newest picture
(G ground, U up, D down, other), and the list of changed rows with Qmax > 50.
Not a score prediction: after the first changed decision the real game would diverge.
Usage (as a module): from evalc import evaluate; evaluate("name", [("9.weight", (4, 153), +0.1), ...])"""
import numpy as np

from p3c import HAS_A, HERE, SHORT, load_trace, weights, exact_hidden

_cache = {}


def _load(call):
    if call not in _cache:
        t, _ = load_trace(call)
        rows, h, q = exact_hidden(call)
        P = np.load(HERE / f"lab_{call:03d}.npz")
        ep, act = t["episode"], t["action"]
        prev = np.array([HAS_A[act[r - 1]] if r > 0 and ep[r - 1] == ep[r] else False for r in rows])
        _cache[call] = dict(t=t, rows=rows, h=h.astype(np.float64), ph=P["phase"][rows], prevA=prev,
                            x=t["x_before"][rows], ep=ep[rows], pos=None)
        r0 = {}
        pos = np.zeros(len(rows), int)
        for k, r in enumerate(rows):
            e = ep[r]
            if e not in r0:
                r0[e] = np.flatnonzero(ep == e)[0]
            pos[k] = r - r0[e]
        _cache[call]["pos"] = pos
    return _cache[call]


def apply(edits, w=None):
    w = {k: v.copy() for k, v in (w or weights(1)).items()}
    for name, idx, delta in edits:
        w[name][idx] = np.float32(w[name][idx] + delta)
    return w


def qs(call, w):
    d = _load(call)
    return d["h"] @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64)


def evaluate(name, edits, show=40, quiet=False):
    w1 = weights(1)
    wn = apply(edits, w1)
    out = {}
    for call in (0, 1):
        d = _load(call)
        q0, q1 = qs(call, w1), qs(call, wn)
        a0, a1 = q0.argmax(1), q1.argmax(1)
        qmax = q0.max(1)
        ch = a0 != a1
        reg = np.where(qmax <= 5, 0, np.where(qmax <= 50, 1, 2))
        ph = d["ph"]
        phc = np.where(ph == 0, "G", np.where(ph == 1, "U", np.where(ph == 2, "D", "o")))
        pa = d["prevA"]
        kinds = np.full(len(a0), "", object)
        kinds[ch & pa & HAS_A[a0] & ~HAS_A[a1]] = "release+"
        kinds[ch & pa & ~HAS_A[a0] & HAS_A[a1]] = "release-"
        kinds[ch & ~pa & ~HAS_A[a0] & HAS_A[a1]] = "press+"
        kinds[ch & ~pa & HAS_A[a0] & ~HAS_A[a1]] = "press-"
        kinds[ch & (kinds == "")] = "same-A"
        out[call] = (ch, reg, kinds, phc)
        if quiet:
            continue
        print(f"\n[{name}] call {call:03d}: changed {ch.sum()}/{len(ch)} | LOW {ch[reg == 0].sum()}/{(reg == 0).sum()}"
              f"  MID {ch[reg == 1].sum()}/{(reg == 1).sum()}  HIGH {ch[reg == 2].sum()}/{(reg == 2).sum()}")
        for k in ("press+", "press-", "release+", "release-", "same-A"):
            m = kinds == k
            if m.any():
                by = {g: int((m & (phc == g)).sum()) for g in "GUDo" if (m & (phc == g)).any()}
                byr = {r: int((m & (reg == i)).sum()) for i, r in enumerate(("LOW", "MID", "HIGH")) if (m & (reg == i)).any()}
                print(f"   {k:9s} {m.sum():4d}  by phase {by}  by regime {byr}")
        trans = {}
        for o, n in zip(a0[ch], a1[ch]):
            trans[f"{SHORT[o]}>{SHORT[n]}"] = trans.get(f"{SHORT[o]}>{SHORT[n]}", 0) + 1
        print("   transitions:", dict(sorted(trans.items(), key=lambda kv: -kv[1])[:10]))
        hi = np.flatnonzero(ch & (qmax > 50))
        print(f"   changed rows with Qmax > 50: {len(hi)}" + (" (first %d)" % show if len(hi) > show else ""))
        for j in hi[:show]:
            print(f"     e{d['ep'][j]:2d} p{d['pos'][j]:3d} x{d['x'][j]:4d} {phc[j]} prevA {int(pa[j])} {SHORT[a0[j]]:>3s}>{SHORT[a1[j]]:<3s} "
                  f"gap {q0[j, a0[j]] - q0[j, a1[j]]:5.2f} Qmax {qmax[j]:5.1f} {kinds[j]}")
    return out, wn


def rows_detail(call, wn, picks):
    """picks: list of (ep, pos) -> print try1 vs edited choice and Q gaps."""
    d = _load(call)
    w1 = weights(1)
    q0, q1 = qs(call, w1), qs(call, wn)
    for e, p in picks:
        j = np.flatnonzero((d["ep"] == e) & (d["pos"] == p))
        if not len(j):
            continue
        j = j[0]
        a0, a1 = q0[j].argmax(), q1[j].argmax()
        s0 = np.sort(q1[j])
        print(f"   c{call} e{e:2d} p{p:3d} x{d['x'][j]:4d} {'GUDA?'[d['ph'][j]]} prevA {int(d['prevA'][j])}: try1 {SHORT[a0]} -> edit {SHORT[a1]} "
              f"(new margin {s0[-1] - s0[-2]:.2f}; RAB-RB {q1[j][4] - q1[j][3]:+.2f}, RAB-noop {q1[j][4] - q1[j][0]:+.2f})")
