"""Record evaluation episodes as full-colour MP4 videos (stage-3 protocol "Videos", stage-4 1-2 test).

The episodes are the SAME episodes the evaluator scores: record_episodes() runs
mario_common.evaluate itself (same seed, eps, random starts, end conditions) on make_env, with
two passive wrappers spliced into the env chain:

    gym_super_mario_bros env (RGB 240x256, one step = one emulator frame)
      FrameTap            <- NEW: copies every emulator frame (+ x_pos, NES button byte) out
    JoypadSpace -> SkipFrame(4) -> grayscale -> resize -> FrameStack   (unchanged)
      StepTap             <- NEW: counts agent steps, labels each step start / policy / eps

Neither wrapper changes an observation, reward, termination or info, nor draws a random number,
so the rows evaluate() returns while recording are the rows it returns without recording
(record_episodes checks max_x / length / return against a reference row: `matches_eval`).

Which episode is being played: evaluate() resets once per episode, but redraws a random start that
ends the episode (more resets), and calls on_episode_start() once per episode AFTER the start. So
frames since the last reset are buffered (the prefix is at most 30 agent steps), and on
on_episode_start() the recorder learns the episode index: a selected episode opens its writer and
flushes the buffered prefix; the next reset (or env.close) closes it.

Writer: cv2.VideoWriter with the 'mp4v' fourcc (MPEG-4 Part 2; plays in VLC / Windows Media Player,
not in every browser). OpenCV's pip wheel has no working H.264 encoder here, and imageio/ffmpeg are
not in the venv. fps = 60 / frame_stride (stride 1 = every emulator frame = real time).
Overlay: a bar above the 2x-scaled frame with run label, level, episode, agent step, x and the
action ("R" = right, "RA" = right+A, "NOOP"), coloured by its source (start prefix, policy, eps).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

# NES button bytes of our action set (nes_py: right = 0b10000000, A = 0b00000001)
BUTTON_NAMES = {0: "NOOP", 128: "R", 129: "RA"}
SOURCE_COLOURS = {"start": (160, 160, 160), "policy": (255, 255, 255), "eps": (0, 165, 255)}  # BGR
SCALE = 2
BAR_H = 44
NES_FPS = 60


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --- passive taps ------------------------------------------------------------------------------
class FrameTap(gym.Wrapper):
    """Below JoypadSpace: forwards everything unchanged, hands each RGB frame to `sink`."""

    def __init__(self, env: gym.Env, sink: "EpisodeRecorder") -> None:
        super().__init__(env)
        self._sink = sink

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._sink.on_reset(obs, info)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._sink.on_frame(obs, info, int(action))
        return obs, reward, terminated, truncated, info


class StepTap(gym.Wrapper):
    """Outermost: counts agent steps and tells the recorder whether the policy chose this action."""

    def __init__(self, env: gym.Env, sink: "EpisodeRecorder") -> None:
        super().__init__(env)
        self._sink = sink

    def step(self, action):
        self._sink.on_agent_step()
        return self.env.step(action)


def make_recording_env(level: str, sink: "EpisodeRecorder", resize_backend: str = "torch",
                       obs_type: str = "pixels") -> gym.Env:
    """baseline_ddqn.env.make_env(level) with FrameTap under JoypadSpace and StepTap on top."""
    from nes_py.wrappers import JoypadSpace

    from baseline_ddqn.env import make_env

    env = make_env(level=level, resize_backend=resize_backend, obs_type=obs_type)
    e = env
    while not isinstance(e, JoypadSpace):
        e = e.env
    e.env = FrameTap(e.env, sink)
    return StepTap(env, sink)


# --- frames -> mp4 / contact sheet ---------------------------------------------------------------
def _overlay(frame_rgb: np.ndarray, lines: tuple[str, str], colour: tuple[int, int, int]) -> np.ndarray:
    import cv2

    big = cv2.resize(frame_rgb, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    big = cv2.cvtColor(big, cv2.COLOR_RGB2BGR)
    bar = np.zeros((BAR_H, big.shape[1], 3), np.uint8)
    cv2.putText(bar, lines[0], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, lines[1], (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, big])


@dataclass
class _Frame:
    rgb: np.ndarray
    step: int
    x: int
    button: int | None
    source: str


@dataclass
class EpisodeVideo:
    """One recorded episode (filled while it plays)."""

    episode: int
    path: Path
    frames: int = 0
    agent_steps: int = 0
    keep: list = field(default_factory=list)      # thinned frames for the contact sheet
    keep_stride: int = 1
    last: Any = None


class EpisodeRecorder:
    """Receives the taps' callbacks; writes the selected episodes (dict episode -> mp4 path)."""

    KEEP_MAX = 256

    def __init__(self, wanted: dict[int, Path], header: str, level: str, frame_stride: int = 1) -> None:
        self.wanted, self.header, self.level = dict(wanted), header, level
        self.frame_stride = max(1, int(frame_stride))
        self.fps = NES_FPS / self.frame_stride
        self.episode = -1
        self.step = 0
        self._policy_called = False
        self._policy_started = False
        self._source = "start"
        self._buffer: list[_Frame] = []
        self._writer = None
        self._current: EpisodeVideo | None = None
        self.done: dict[int, EpisodeVideo] = {}

    # policy / evaluate hooks
    def wrap_policy(self, policy: Callable[[np.ndarray], int]) -> Callable[[np.ndarray], int]:
        def fn(obs):
            self._policy_called = True
            return policy(obs)
        return fn

    def on_episode_start(self) -> None:
        self.episode += 1
        self._policy_started = True
        if self.episode in self.wanted:
            self._open(self.episode)
            for fr in self._buffer:
                self._emit(fr)
        self._buffer = []

    # env taps
    def on_reset(self, obs, info) -> None:
        self._close()
        self.step, self._policy_started, self._policy_called, self._source = 0, False, False, "start"
        self._buffer = []
        self._push(_Frame(np.array(obs, copy=True), 0, int(info.get("x_pos", 0)), None, "start"))

    def on_agent_step(self) -> None:
        self.step += 1
        if not self._policy_started:
            self._source = "start"
        else:
            self._source = "policy" if self._policy_called else "eps"
        self._policy_called = False

    def on_frame(self, obs, info, button: int) -> None:
        if self._current is None and self._policy_started:
            return  # an episode we do not record
        self._push(_Frame(np.array(obs, copy=True), self.step, int(info.get("x_pos", 0)), button, self._source))

    def close(self) -> None:
        self._close()

    # internals
    def _push(self, fr: _Frame) -> None:
        if self._current is not None:
            self._emit(fr)
        elif not self._policy_started:
            self._buffer.append(fr)

    def _open(self, ep: int) -> None:
        import cv2

        path = Path(self.wanted[ep])
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = 256 * SCALE, 240 * SCALE + BAR_H
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if not self._writer.isOpened():
            raise RuntimeError(f"cv2.VideoWriter could not open {path} (mp4v)")
        self._current = EpisodeVideo(ep, path)

    def _emit(self, fr: _Frame) -> None:
        cur = self._current
        idx = cur.frames
        cur.frames += 1
        cur.agent_steps = fr.step
        cur.last = fr
        if idx % self.frame_stride:
            return
        if idx % cur.keep_stride == 0:
            cur.keep.append(fr)
            if len(cur.keep) >= self.KEEP_MAX:
                cur.keep = cur.keep[::2]
                cur.keep_stride *= 2
        self._writer.write(self._render(fr, cur.episode))

    def _render(self, fr: _Frame, ep: int) -> np.ndarray:
        act = "-" if fr.button is None else BUTTON_NAMES.get(fr.button, str(fr.button))
        lines = (f"{self.header}",
                 f"{self.level}  ep {ep}  step {fr.step}  x {fr.x}  action {act} ({fr.source})")
        return _overlay(fr.rgb, lines, SOURCE_COLOURS.get(fr.source, (255, 255, 255)))

    def _close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._current is not None:
            self.done[self._current.episode] = self._current
            self._current = None


def contact_sheet(video: EpisodeVideo, header: str, level: str, path: Path, n: int = 8, cols: int = 4) -> Path:
    """n frames evenly spread over the episode (last = final frame), 1x scale, grid PNG."""
    import cv2

    frames = list(video.keep)
    if video.last is not None and (not frames or frames[-1] is not video.last):
        frames.append(video.last)
    idx = np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))
    tiles = []
    for i in idx:
        fr = frames[i]
        t = cv2.cvtColor(fr.rgb, cv2.COLOR_RGB2BGR).copy()
        cv2.rectangle(t, (0, 0), (255, 16), (0, 0, 0), -1)
        cv2.putText(t, f"step {fr.step}  x {fr.x}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    title = np.zeros((22, sheet.shape[1], 3), np.uint8)
    cv2.putText(title, f"{header} | {level} ep {video.episode}", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    sheet = np.vstack([title, sheet])
    sheet = cv2.resize(sheet, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)  # keep the PNG small
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return path


# --- episode selection ---------------------------------------------------------------------------
SELECTIONS = ("best", "median", "worst", "first")


def select_episode(rows: list[dict[str, Any]], how: str) -> int:
    """Episode index from evaluate() rows. best: flag, then max_x, then shorter; median: the row at
    the lower-middle position of the (max_x, length, episode) order; worst: lowest max_x."""
    done = [r for r in rows if r.get("end_reason") != "stop_file"]
    if not done:
        raise ValueError("no finished episodes to select from")
    if how == "first":
        return int(min(int(r["episode"]) for r in done))
    if how == "best":
        return int(min(done, key=lambda r: (-int(r["flag_get"]), -int(r["max_x"]), int(r["length"]),
                                            int(r["episode"])))["episode"])
    order = sorted(done, key=lambda r: (int(r["max_x"]), int(r["length"]), int(r["episode"])))
    if how == "worst":
        return int(order[0]["episode"])
    if how == "median":
        return int(order[(len(order) - 1) // 2]["episode"])
    raise ValueError(f"select must be one of {SELECTIONS}, got {how!r}")


def same_episode(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (int(a["max_x"]) == int(b["max_x"]) and int(a["length"]) == int(b["length"])
            and int(a["flag_get"]) == int(b["flag_get"]) and abs(float(a["return"]) - float(b["return"])) < 1e-3)


def record_episodes(policy, level: str, wanted: dict[int, Path], header: str, eval_kwargs: dict[str, Any],
                    frame_stride: int = 1) -> tuple[dict[str, Any], EpisodeRecorder]:
    """Play episodes 0..max(wanted) with mario_common.evaluate on the recording env; write the wanted ones.

    `policy` is a generalization.loaders.LoadedPolicy (begin_eval is called here).
    eval_kwargs: seed, eps, random_start_max, start_mode, max_steps_per_episode, resize_backend.
    """
    from mario_common.evaluate import evaluate

    rec = EpisodeRecorder(wanted, header, level, frame_stride=frame_stride)
    kw = dict(eval_kwargs)
    backend = kw.pop("resize_backend", "torch")
    policy.begin_eval(kw["seed"])

    def on_start():
        policy.on_episode_start()
        rec.on_episode_start()

    try:
        res = evaluate(rec.wrap_policy(policy), make_env_fn=lambda: make_recording_env(level, rec, backend, policy.obs_type),
                       episodes=max(wanted) + 1, on_episode_start=on_start, level=level, **kw)
    finally:
        rec.close()
    return res, rec


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
