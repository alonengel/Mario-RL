"""Shared pieces of the human baseline: buttons, the recording file format, and a deterministic replay.

A recording is the NES controller byte of every emulator frame (60 per second), run-length encoded,
plus the level, the look ("plain" or a recolor condition) and the result. gym-super-mario-bros is
deterministic given the button sequence, so replaying the bytes from reset() plays the same game again,
frame for frame. That is how the project makes its agent videos too (generalization/video.py re-runs
the seeded episode); a human has no seed, so the bytes themselves are the record.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "public" / "project" / "src"
FORMAT = "mario-human-recording/1"
FRAME_CAP = 8000          # the agents' 2,000-step cap x frame skip 4
NES_FPS = 60

# nes_py JoypadSpace bit layout
BITS = {"right": 0b10000000, "left": 0b01000000, "down": 0b00100000, "up": 0b00010000,
        "B": 0b00000010, "A": 0b00000001}
# the project's `complex12` set (public/project/src/action_set.py), the agents' 12 choices
COMPLEX12 = [["NOOP"], ["right"], ["right", "A"], ["right", "B"], ["right", "A", "B"], ["A"], ["left"],
             ["left", "A"], ["left", "B"], ["left", "A", "B"], ["down"], ["up"]]

NEW_LEVELS = ["2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1"]   # Baruh's "new levels" (stage 8)
TABLE_LEVELS = [("1-1", "plain"), ("1-1", "dark_sky"), ("1-2", "plain"), ("1-3", "plain")] + \
               [(lv, "plain") for lv in NEW_LEVELS]


def combo_byte(buttons: Iterable[str]) -> int:
    b = 0
    for name in buttons:
        b |= BITS.get(name, 0)
    return b


COMPLEX12_BYTES = {combo_byte(c) for c in COMPLEX12}


def byte_names(b: int) -> str:
    names = [n for n, bit in BITS.items() if b & bit]
    return "+".join(names) if names else "NOOP"


def snap_complex12(b: int) -> int:
    """Map any pressed combination to one of the agents' 12 choices (drop the least important buttons)."""
    if b & BITS["left"] and b & BITS["right"]:
        b &= ~BITS["left"]
    if b in COMPLEX12_BYTES:
        return b
    for drop in ("up", "down", "B", "A"):          # e.g. right+down -> right, A+B -> A
        if b & BITS[drop]:
            b &= ~BITS[drop]
            if b in COMPLEX12_BYTES:
                return b
    return b if b in COMPLEX12_BYTES else 0


def rle_encode(seq: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for v in seq:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def rle_decode(runs: list[list[int]]) -> list[int]:
    return [v for v, n in runs for _ in range(n)]


def make_raw_env(level: str):
    """The bare emulator env: one step = one frame, action = the NES controller byte (0-255)."""
    import gym_super_mario_bros
    return gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0")


def recolor_fn(condition: str) -> Callable[[np.ndarray], np.ndarray]:
    """What the player sees. "plain" = unchanged; others come from the project's B0 recolor test."""
    if condition == "plain":
        return lambda rgb: rgb
    sys.path.insert(0, str(SRC))
    from innovation_eval.recolor import recolor   # noqa: E402  (same colors as Baruh's black-sky row)
    return lambda rgb: recolor(rgb, condition)


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0]}
    for pkg in ("gym-super-mario-bros", "nes-py", "gymnasium", "gym"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


class Tracker:
    """Collects the per-game numbers the agents are scored on (max_x, flag, return, length)."""

    def __init__(self) -> None:
        self.frames = 0
        self.ret = 0.0
        self.max_x = 0
        self.info: dict = {}

    def step(self, reward: float, info: dict) -> None:
        self.frames += 1
        self.ret += float(reward)
        self.max_x = max(self.max_x, int(info.get("x_pos", 0)))
        self.info = info

    def result(self, end_reason: str) -> dict:
        i = self.info
        return {"frames": self.frames, "agent_steps_equiv": -(-self.frames // 4), "seconds": round(self.frames / NES_FPS, 2),
                "max_x": self.max_x, "flag_get": bool(i.get("flag_get", False)), "end_reason": end_reason,
                "return": round(self.ret, 1), "x_pos_end": int(i.get("x_pos", 0)), "score": int(i.get("score", 0)),
                "coins": int(i.get("coins", 0)), "time_left": int(i.get("time", 0))}


def end_reason_of(terminated: bool, truncated: bool, info: dict, frames: int) -> str | None:
    if info.get("flag_get"):
        return "flag"
    if terminated:
        return "death"
    if truncated:
        return "truncated"
    if frames >= FRAME_CAP:
        return "cap"
    return None


def replay(rec: dict, on_frame: Callable[[np.ndarray, int, dict, int], None] | None = None) -> dict:
    """Play the recorded bytes on a fresh env; returns the result dict (compare with rec["result"])."""
    env = make_raw_env(rec["level"])
    env.reset()
    seq = rle_decode(rec["buttons_rle"])
    tr = Tracker()
    reason = None
    for k, b in enumerate(seq):
        frame, r, term, trunc, info = env.step(b)
        tr.step(r, info)
        if on_frame is not None:
            on_frame(frame, k, info, b)
        reason = end_reason_of(term, trunc, info, tr.frames)
        if reason:
            break
    env.close()
    return tr.result(reason or rec["result"]["end_reason"])


SAME_KEYS = ("frames", "max_x", "flag_get", "x_pos_end", "return")


def same_result(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in SAME_KEYS)


def load(path: str | Path) -> dict:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    if rec.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    return rec
