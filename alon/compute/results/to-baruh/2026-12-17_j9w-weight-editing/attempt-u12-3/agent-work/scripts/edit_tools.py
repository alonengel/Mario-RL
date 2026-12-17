"""Build, check and inspect hand edits.

effect(w, call): recompute Q for every rebuilt row of a recorded call with weights w (cached conv features ->
Linear 7 -> ReLU -> Linear 9) and compare the greedy action with the recorded network's greedy action.
This only shows the IMMEDIATE decision change on recorded states, not what the game would do afterwards.
"""
import json

import numpy as np

from common import NAMES, ROOT, cached_features, load_trace, load_weights

EDITABLE = ("7.weight", "7.bias", "9.weight", "9.bias")


def base():
    return {k: v.copy() for k, v in load_weights(ROOT / "base.npz").items()}


def check_and_save(w, path):
    b = load_weights(ROOT / "base.npz")
    assert set(w) == set(b)
    for k in b:
        assert w[k].dtype == np.float32 and w[k].shape == b[k].shape, k
        assert np.isfinite(w[k]).all(), k
        if k not in EDITABLE:
            assert w[k].tobytes() == b[k].tobytes(), f"{k} changed"
    np.savez(path, **w)
    changed = {k: int((w[k] != b[k]).sum()) for k in EDITABLE if (w[k] != b[k]).any()}
    l2 = {k: float(np.sqrt(((w[k].astype(np.float64) - b[k]) ** 2).sum())) for k in changed}
    print("saved", path, "changed entries:", changed, "l2:", {k: round(v, 4) for k, v in l2.items()})


def q_and_h(w, call):
    rows, f = cached_features(call)
    z = f.astype(np.float32) @ w["7.weight"].T + w["7.bias"]
    h = np.maximum(z, 0)
    return rows, h @ w["9.weight"].T + w["9.bias"], h


def effect(w, call=0, ref=None, show=25, quiet=False):
    """Compare greedy actions under w with those under ref (default: the weights that played the call)."""
    t, res = load_trace(call)
    rows, q_new, _ = q_and_h(w, call)
    if ref is None:
        q_old = t["q"][rows]
    else:
        q_old = q_and_h(ref, call)[1]
    a_old, a_new = q_old.argmax(1), q_new.argmax(1)
    qmax = q_old.max(1)
    ch = a_old != a_new
    out = {"rows": int(len(rows)), "changed": int(ch.sum())}
    for name, s in (("low(Qmax<=5)", qmax <= 5), ("mid(5-50)", (qmax > 5) & (qmax <= 50)), ("high(>50)", qmax > 50)):
        out[name] = f"{int(ch[s].sum())}/{int(s.sum())} = {ch[s].mean() if s.any() else 0:.3f}"
        if not quiet and s.any() and ch[s].any():
            trans = {}
            for o, n in zip(a_old[s & ch], a_new[s & ch]):
                key = f"{NAMES[o]}->{NAMES[n]}"
                trans[key] = trans.get(key, 0) + 1
            out[name + " transitions"] = dict(sorted(trans.items(), key=lambda kv: -kv[1])[:12])
    if not quiet:
        print(json.dumps(out, indent=1))
        hi = np.flatnonzero(ch & (qmax > 20))
        print(f"changed rows with Qmax>20: {len(hi)} (showing {min(show, len(hi))})")
        for j in hi[:show]:
            r = rows[j]
            gap = q_old[j, a_old[j]] - q_old[j, a_new[j]]
            print(f"  ep {t['episode'][r]:2d} pos {t['step'][r]:4d} x {t['x_before'][r]:4d} {NAMES[a_old[j]]:6s}->{NAMES[a_new[j]]:6s} "
                  f"old gap {gap:6.2f} Qmax {qmax[j]:6.1f}")
    return out, rows, a_old, a_new
