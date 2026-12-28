"""v4 (2026-12-27): + black-sky clips (game and video both recolored), the exact planner, compression rows.
Record one representative (median) test game per agent: clean H.264 clip + what the agent 'thought' at every decision.
usage: python record_clips.py <name> <out folder>      (reads the Mario-RL-mt clone; writes only to <out>)"""
import json, os, subprocess, sys
# the button set must be chosen before the game is imported
BTN = {"seven": "simple7", "map22": "simple7", "map22n": "simple7", "twelve": "complex12", "random7": "simple7", "random12": "complex12"}.get(sys.argv[1], "complex12" if sys.argv[1].startswith("b12") else "right2")
os.environ["MARIO_ACTIONS"] = BTN
from pathlib import Path
P = Path("A:/courses/reinforcement learning/project")
sys.path.insert(0, str(P / ("Mario-RL-b12" if sys.argv[1].startswith("b12") else "Mario-RL-mt") / "public/project/src"))
import numpy as np, torch
torch.set_num_threads(2)
from generalization.loaders import load_checkpoint, make_reference
from generalization.video import EpisodeRecorder, make_recording_env, select_episode, same_episode
from mario_common.evaluate import evaluate
FF = next((P / "venvs/media/Lib/site-packages/imageio_ffmpeg/binaries").glob("ffmpeg*.exe"))
N = P / "node-networks/checkpoints"
Z = N / "2026-12-14_j3z-write-from-zero/attempt-z1/final-agent/checkpoint_final.pt"
PPO = next(N.glob("**/ppo-g09-lr0.00025-b128_rs15_1-1_s10/checkpoint_final.zip"))
MAP = next(N.glob("2026-12-09_j2-object-grid/**/grid_ddqn_n3duel_s0/checkpoint_final.pt"))
DQ = next(N.glob("2026-11-21_stage2-ddqn-1M/**/checkpoint_final.pt"))
FAB = N / "2026-12-12_j3-c1-fable/attempt1-a5/final-agent/checkpoint_final.pt"
HZ = P / "runs/weight-editing/2026-12-13_c2-references/final-hazard/checkpoint_final.pt"
CL = {"random": (None, "1-1"), "ddqn": (DQ, "1-1"), "ppo": (PPO, "1-1"), "map": (MAP, "1-1"), "zero": (Z, "1-1"),
      "ppo12": (PPO, "1-2"), "zero51": (Z, "5-1"), "zero12": (Z, "1-2"), "fable": (FAB, "1-1"), "hazard": (HZ, "1-1")}
SEVEN = next(N.glob("**/alt3_ddqn_7act_s0_r2/checkpoint_final.pt")); G22 = next(N.glob("**/ppo-grid22_s0/checkpoint_final.zip"))
CL |= {"seven": (SEVEN, "1-1"), "map22": (G22, "1-1"), "map22n": (G22, "2-1"), "twelve": (P / "runs/stage-8-levels/ppo-many22-b12_s0/checkpoint_final.zip", "1-1"),
       "random7": (None, "1-1"), "random12": (None, "1-1")}
# 12 buttons (added 2026-12-17): always the first run of a row, so that no seed is picked for its look; the AI repair is o12-4 (best practice score)
J9 = P / "runs/j9-twelve-buttons"
CL |= {"b12ddqn": (J9 / "ddqn-base-b12_s0/checkpoint_final.pt", "1-1"), "b12map": (J9 / "ddqn-grid-n3duel-b12_s0/checkpoint_final.pt", "1-1"),
       "b12ppo": (J9 / "ppo-g09-b128-b12_s10/checkpoint_final.zip", "1-1"), "b12map22": (J9 / "ppo-grid22-b12_s0/checkpoint_final.zip", "1-1"),
       "b12map22n": (J9 / "ppo-grid22-b12_s0/checkpoint_final.zip", "2-1"), "b12color22": (J9 / "ppo-color22-b12_s0/checkpoint_final.zip", "1-1"),
       "b12opus": (P / "node-networks/b12-ai/opus/j9w-o12-4_final-agent_checkpoint_final.pt", "1-1"),
       "b12zero": (P / "node-networks/b12-ai/fable/j9w-z12-1_final-agent_checkpoint_final.pt", "1-1"),   # added 2026-12-18
       "b12warp": (P / "node-networks/b12-ai/opus-zero/j9w-zo12-1_final-agent_checkpoint_final.pt", "1-1")}   # added 2026-12-21: first Opus session
CL |= {"b12dqn3": (J9 / "ddqn-n3duel-b12_s0/checkpoint_final.pt", "1-1"), "b12fixmap": (P / "node-networks/b12-ai/fable/j9w-fm12-1_final-agent_checkpoint_final.pt", "1-1")}   # talk v3, 2026-12-27: first run of each row

CL |= {"b12ppomap": (J9 / "ppo-grid-g09-b12_s10/checkpoint_final.zip", "1-1"), "b12ppon": (J9 / "ppo-nr-b12_s0/checkpoint_final.zip", "1-1"),
       "b12ppomapn": (J9 / "ppo-grid-nr-b12_s0/checkpoint_final.zip", "1-1"),
       "b12rules": (P / "runs/weight-editing/2026-12-15_c2-references-b12/final-hazard/checkpoint_final.pt", "1-1"),
       "b12dqn3sky": (J9 / "ddqn-n3duel-b12_s0/checkpoint_final.pt", "1-1"), "b12mapsky": (J9 / "ddqn-grid-n3duel-b12_s0/checkpoint_final.pt", "1-1"),
       "b12pposky": (J9 / "ppo-g09-b128-b12_s10/checkpoint_final.zip", "1-1"),
       "b12enc": (J9 / "ppo-enc-next-e0-b12_s0/checkpoint_final.zip", "1-1"),
       "b12zc": (P / "node-networks/b12-ai/fable/j9w-zc12-1_final-agent_checkpoint_final.pt", "1-1"),
       "b12cells": (J9 / "cells-fine-b12_s0/table_final.npz", "1-1"),
       # talk v5, 2026-12-28: Baruh asked for the BEST attempt of each repair row
       "b12fm3": (P / "node-networks/b12-ai/fable/j9w-fm12-3_final-agent_checkpoint_final.pt", "1-1"),
       "b12f3": (P / "node-networks/b12-ai/fable/j9w-f12-3_final-agent_checkpoint_final.pt", "1-1"),
       "b12gridbase": (J9 / "ddqn-grid-base-b12_s0/checkpoint_final.pt", "1-1")}   # talk v4, 2026-12-27: first run of each row
COND = "dark_sky" if sys.argv[1].endswith("sky") else None
name, out = sys.argv[1], Path(sys.argv[2]); path, level = CL[name]
if name == "b12cells":
    from cell_solver.cells import FALLBACK
    from cell_solver.train import CellPolicy, load_tables
    pol = CellPolicy(FALLBACK["fine"], load_tables(path, FALLBACK["fine"]))
    pol.obs_type, pol.algo = "pixels", "cells"
    pol.begin_eval = lambda seed: None; pol.on_episode_start = lambda: None
else:
    pol = make_reference("random") if path is None else load_checkpoint(path)
from innovation_eval.master_table import recolored_env
from innovation_eval.recolor import RecolorObservation, recolor
from baseline_ddqn.env import SkipFrame
def _hook(env):
    if COND:
        e = env
        while not isinstance(e.env, SkipFrame): e = e.env
        e.env = RecolorObservation(e.env, COND)
    if name == "b12cells": pol.env = env
    return env
KW = dict(seed=1000, eps=0.05, random_start_max=30, start_mode="mixed", max_steps_per_episode=2000)

@torch.no_grad()
def think(obs):
    """Q values (DDQN) or button odds (PPO) for this observation; None for random."""
    if hasattr(pol, "net"):
        return [round(float(v), 3) for v in pol.net(torch.from_numpy(np.asarray(obs, np.uint8)).unsqueeze(0), model="online")[0]]
    if hasattr(pol, "model"):
        t, _ = pol.model.policy.obs_to_tensor(np.asarray(obs))
        return [round(float(v), 4) for v in pol.model.policy.get_distribution(t).distribution.probs[0]]
    return None

class Rec(EpisodeRecorder):
    log, proc, pend, last = None, None, None, -1
    def wrap_policy(self, policy):
        def fn(obs):
            self._policy_called = True
            a = policy(obs)
            if self._current is not None:
                g = np.asarray(obs)[-1] if pol.obs_type == "grid" else None
                self.pend = (think(obs), "".join(map(str, g.ravel())) if g is not None else None)
            return a
        return fn
    def _open(self, ep):
        from generalization.video import EpisodeVideo
        self._current = EpisodeVideo(ep, self.wanted[ep]); self.log = []
        self.proc = subprocess.Popen([str(FF), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x240", "-r", "60",
            "-i", "-", "-vf", "scale=512:480:flags=neighbor", "-c:v", "libx264", "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p",
            "-g", "120", "-movflags", "+faststart", str(self.wanted[ep])], stdin=subprocess.PIPE)
    def _emit(self, fr):
        c = self._current
        if fr.step != self.last and fr.button is not None:
            q, g = (self.pend or (None, None)) if fr.source != "start" else (None, None)
            self.log.append({"f": c.frames, "x": fr.x, "b": fr.button, "s": fr.source[0], "q": q if fr.source == "policy" else None, "g": g if fr.source == "policy" else None})
            self.last = fr.step; self.pend = None
        c.frames += 1; c.agent_steps = fr.step
        self.proc.stdin.write((recolor(fr.rgb, COND) if COND else fr.rgb).tobytes())
    def _close(self):
        if self.proc is not None:
            self.proc.stdin.close(); self.proc.wait(); self.proc = None
        if self._current is not None:
            self.done[self._current.episode] = self._current; self._current = None

pol.begin_eval(1000)
pool = evaluate(pol, make_env_fn=lambda: _hook(recolored_env(None, level, pol.obs_type)), episodes=30, level=level, on_episode_start=pol.on_episode_start, **KW)
rows = pool["rows"] if "rows" in pool else pool["episodes_rows"]
ep = select_episode(rows, "median")
rec = Rec({ep: out / f"{name}.mp4"}, name, level)
pol.begin_eval(1000)
def start(): pol.on_episode_start(); rec.on_episode_start()
res = evaluate(rec.wrap_policy(pol), make_env_fn=lambda: _hook(make_recording_env(level, rec, "torch", pol.obs_type)), episodes=ep + 1, on_episode_start=start, level=level, **KW)
rec.close()
a = next(r for r in rows if int(r["episode"]) == ep); b = next(r for r in (res["rows"] if "rows" in res else res["episodes_rows"]) if int(r["episode"]) == ep)
info = {"name": name, "level": level, "episode": ep, "max_x": int(a["max_x"]), "flag": bool(a["flag_get"]), "mean": round(float(np.mean([r["max_x"] for r in rows])), 1),
        "flags": int(sum(int(r["flag_get"]) for r in rows)), "kind": pol.algo, "same_as_eval": same_episode(a, b), "frames": rec.done[ep].frames, "net": str(path), "buttons": BTN}
(out / f"{name}.json").write_text(json.dumps({**info, "log": rec.log}, separators=(",", ":")), encoding="utf-8")
print(json.dumps(info))
