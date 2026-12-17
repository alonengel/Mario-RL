"""Shared helpers for the landing area (offline only; never plays, never runs mario_tool.py as a program).

- NETS: weight files (base, try1, try2, try3a, try3 = step 3)
- CALL_NET: which network played each call 0-4
- load(call): dict with trace columns for the valid rows, state-table columns, and the cache of la01_cache.py
  (try3 pre-activations of all 512 units, try3 Q, recorded-network Q check)
- feats(call): float32 conv features (3136) of the valid rows (la01_cache.py writes feat_CALL.npy)
- cells(W7row, F): per-cell contribution (n, 7, 7) of a Linear-7 row to the pre-activation
- ZONES: coarse level zones (critic/crlib.py zones)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))
from util import load_call, load_weights, valid_rows, obs_for, qh, features, NAMES, write_png, montage, stack_index  # noqa

SH = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
HL = np.isin(np.arange(12), [6, 7, 8, 9])
HB = np.isin(np.arange(12), [3, 4, 8, 9])
HR = np.isin(np.arange(12), [1, 2, 3, 4])
NETS = {"base": ROOT / "base.npz", "try1": ROOT / "work" / "try1.npz", "try2": ROOT / "work" / "try2.npz",
        "try3a": ROOT / "work" / "try3a.npz", "try3": ROOT / "work" / "try3.npz"}
CALL_NET = {0: "base", 1: "try1", 2: "try2", 3: "try3a", 4: "try3"}
PROTECTED = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
CALLS = (0, 1, 2, 3, 4)

ZONES = [("START", 0, 200), ("G1", 200, 330), ("RUN1", 330, 560), ("P2", 560, 640), ("GAP23", 640, 714),
         ("P3", 714, 770), ("GAP34", 770, 880), ("P4", 880, 944), ("PIT1RUN", 944, 1104), ("PIT1", 1104, 1136),
         ("MID", 1136, 1290), ("PIT2RUN", 1290, 1376), ("PIT2", 1376, 1424), ("PAIR", 1424, 1600),
         ("LATE", 1600, 99999)]
ZNAMES = [z[0] for z in ZONES]
STATE_KEYS = ("on_ground", "airborne", "ascending", "descending", "a_held_prev", "a_run", "mario_row_bottom",
              "mario_row_top", "mario_col", "mario_col_pred", "jump_start", "can_jump", "landing", "dy", "camera_x",
              "mario_screen_x", "found", "mario_reliable", "blocked", "stuck_q", "prev_action", "dx", "dx_prev",
              "at_stand_row", "solid_below", "gap_below", "at_left_edge", "ep_end", "steps_to_end", "ep_max_x",
              "greedy", "a_pref")


def zone_idx(x):
    x = np.asarray(x)
    out = np.zeros(x.shape, dtype=np.int64)
    for i, (_, lo, hi) in enumerate(ZONES):
        out[(x >= lo) & (x < hi)] = i
    return out


def zname(x):
    return ZNAMES[int(zone_idx(np.array([x]))[0])]


def nets():
    return {k: load_weights(v) for k, v in NETS.items()}


def try3():
    return load_weights(NETS["try3"])


def load(call, with_state=True, with_cache=True):
    res, tr = load_call(call)
    d = {"res": res, "call": call, "tr": tr}
    if with_cache:
        c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
        r = c["rows"]
        for k, v in c.items():
            d[k] = v
    else:
        r = valid_rows(tr)
    d["rows"] = r
    for k in ("episode", "step", "x_before", "action", "random", "q"):
        d[k] = tr[k][r]
    if with_state:
        z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
        for k in STATE_KEYS:
            if k in z:
                d["s_" + k] = z[k][r]
        d["z_all"] = z
    d["ep_max"] = np.array([res["episodes"][int(e)]["max_x"] for e in d["episode"]])
    d["ep_end"] = np.array([res["episodes"][int(e)]["end"] for e in d["episode"]])
    d["zone"] = zone_idx(d["x_before"])
    return d


def feats(call, mmap=True):
    return np.load(HERE / f"feat_{call:03d}.npy", mmap_mode="r" if mmap else None)


def cells(row, F):
    """row: (3136,) Linear-7 weights; F: (n, 3136) features -> (n, 7, 7) per-cell contributions (sum over 64 channels)."""
    Wr = np.asarray(row, dtype=np.float64).reshape(64, 7, 7)
    Fr = np.asarray(F, dtype=np.float64).reshape(-1, 64, 7, 7)
    return np.einsum("ncij,cij->nij", Fr, Wr)


def q_from_pre(w, pre):
    h = np.maximum(pre.astype(np.float64), 0.0)
    return h @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64)


def apref(q):
    q = np.atleast_2d(q)
    return q[:, HA].max(1) - q[:, ~HA].max(1)


def check_protected(w, b):
    return all(np.array_equal(w[k], b[k]) for k in PROTECTED)


def shift_cols(o, s, keep_rows=0):
    """Shift picture content right by s columns (float, linear interpolation, edge repeated) in all frames.
    Rows < keep_rows (the HUD) are left unchanged. (Same as critic/crlib.shift_cols.)"""
    o = o.astype(np.float64)
    cols = np.arange(84) - s
    lo = np.clip(np.floor(cols).astype(int), 0, 83)
    hi = np.clip(lo + 1, 0, 83)
    f = cols - np.floor(cols)
    out = o[..., lo] * (1 - f) + o[..., hi] * f
    if keep_rows:
        out[..., :keep_rows, :] = o[..., :keep_rows, :]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def vstate_char(d, k):
    if d["s_on_ground"][k]:
        return "G"
    if d["s_ascending"][k]:
        return "^"
    if d["s_descending"][k]:
        return "v"
    return "-"
