"""Shared helpers for the pair2 area (post-pit-2 Goomba pair, round 5). Offline only: never plays, never runs
mario_tool.py as a program (util.qh imports its forward() for exact replays, as README allows).

- NETS / CALL_NET: weight files and which network played each call 0-5
- load(call): dict with trace columns for the valid rows, state-table columns (prefix s_), and this area's cache
  (q01_cache.py: try4 pre-activations of all 512 units, try4 Q, recorded-network Q, Goomba distances dc1/dc2)
- zones, short action names, A / Left / B masks, a_pref, left lead
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from util import load_call, load_weights, valid_rows, obs_for, qh, features, NAMES, write_png, montage, stack_index  # noqa
from goomba import goombas  # noqa: E402

SH = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
HL = np.isin(np.arange(12), [6, 7, 8, 9])
HB = np.isin(np.arange(12), [3, 4, 8, 9])
HR = np.isin(np.arange(12), [1, 2, 3, 4])
NETS = {"base": ROOT / "base.npz", "try1": ROOT / "work" / "try1.npz", "try2": ROOT / "work" / "try2.npz",
        "try3a": ROOT / "work" / "try3a.npz", "try3": ROOT / "work" / "try3.npz", "try4": ROOT / "work" / "try4.npz"}
CALL_NET = {0: "base", 1: "try1", 2: "try2", 3: "try3a", 4: "try3", 5: "try4"}
PROTECTED = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
CALLS = (0, 1, 2, 3, 4, 5)

ZONES = [("START", 0, 200), ("G1", 200, 330), ("RUN1", 330, 560), ("P2", 560, 640), ("GAP23", 640, 714),
         ("P3", 714, 770), ("GAP34", 770, 880), ("P4", 880, 944), ("PIT1RUN", 944, 1104), ("PIT1", 1104, 1136),
         ("MID", 1136, 1290), ("PIT2RUN", 1290, 1376), ("PIT2", 1376, 1424), ("PAIR", 1424, 1600),
         ("LATE", 1600, 99999)]
ZNAMES = [z[0] for z in ZONES]
STATE_KEYS = ("on_ground", "airborne", "ascending", "descending", "a_held_prev", "a_run", "mario_row_bottom",
              "mario_row_top", "mario_col", "mario_col_pred", "jump_start", "can_jump", "landing", "dy", "camera_x",
              "mario_screen_x", "found", "mario_reliable", "blocked", "prev_action", "dx", "dx_prev", "x_after",
              "at_stand_row", "solid_below", "gap_below", "ep_end", "steps_to_end", "ep_max_x")
# step-1..4 copy units in try4: dest -> (source, threshold, label)
COPIES = {0: (153, 12.0, "C1"), 7: (367, 6.0, "T1"), 1: (189, 20.0, "T2"), 2: (37, 16.5, "T3"), 10: (139, 12.0, "T4"),
          4: (230, 31.0, "P2"), 12: (227, 16.0, "N1"), 5: (122, 18.5, "G1Ra"), 6: (122, 20.5, "G1Rb")}
RESERVED = (3, 8, 9)


def zone_idx(x):
    x = np.asarray(x)
    out = np.zeros(x.shape, dtype=np.int64)
    for i, (_, lo, hi) in enumerate(ZONES):
        out[(x >= lo) & (x < hi)] = i
    return out


def zname(x):
    return ZNAMES[int(zone_idx(np.array([x]))[0])]


def nets(names=None):
    names = names or list(NETS)
    return {k: load_weights(NETS[k]) for k in names}


def try4():
    return load_weights(NETS["try4"])


def load(call, with_state=True, with_cache=True):
    res, tr = load_call(call)
    d = {"res": res, "call": call, "tr": tr}
    if with_cache:
        c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
        for k, v in c.items():
            d[k] = v
        r = c["rows"]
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


def q_from_pre(w, pre):
    h = np.maximum(pre.astype(np.float64), 0.0)
    return h @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64)


def apref(q):
    q = np.atleast_2d(q)
    return q[:, HA].max(1) - q[:, ~HA].max(1)


def llead(q):
    """best Left Q minus best non-Left Q (> 0: a Left action is greedy)."""
    q = np.atleast_2d(q)
    return q[:, HL].max(1) - q[:, ~HL].max(1)


def check_protected(w, b):
    return all(np.array_equal(w[k], b[k]) for k in PROTECTED)


def vstate(d, k):
    if d["s_on_ground"][k]:
        return "G"
    if d["s_ascending"][k]:
        return "^"
    if d["s_descending"][k]:
        return "v"
    if d["s_airborne"][k]:
        return "-"
    return "?"


def goomba_dc(pic, cam, mcol, x):
    """centre distances (Goomba centre - (x + 8)) of the detected ground Goombas ahead (> -20), sorted."""
    gs = goombas(pic, cam, mcol)
    return [cx - x - 8 for cx, nb, nd in gs if cx - x - 8 > -20]
