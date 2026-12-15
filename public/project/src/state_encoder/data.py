"""The encoder dataset: collecting it, and reading it back as stacks and action windows.

Mix, fixed before any encoder was trained (50,000 transitions of 1-1):
    25,000  uniformly random actions (5 streams of 5,000, different seeds)
    25,000  5 trained agents, 5,000 each, eps 0.2: the 3 DDQN and 2 PPO runs on the GTX 1080 (stages 2-3,
            default reward) with the highest evaluation max_x at any eval point, one checkpoint per
            run (PRIMARY_POLICIES; relative to the runs folder)
    + 5,000 random steps of 1-2, for measurement only
Coverage: x 40..2473 of about 3,160 (flag), nearly all below 1,500, and no flag: none of our local agents
plays further with eps 0.2, so the last quarter of the level is NOT in the data (meta.json frames_by_x).
Every episode starts at the level start, ends like a training episode (death, flag, time-out) or after
1,000 steps; a stream's last episode is cut at its quota. Validation = every 10th episode.

Files of one dataset folder:
    frames.npy  (N, 84, 84) uint8, the newest frame of every observation (T + 1 per episode of T steps)
    index.npz   per frame: episode, t, action taken there (-1 at the last frame), x, screen_x, y, airborne,
                xvel, yvel (RAM); per episode: ep_start, ep_steps, ep_stream, ep_val, ep_flag
    meta.json   streams, steps, coverage
The (4, 84, 84) stack is rebuilt from the frames: before t = 3 the first frame is repeated, which is
what the env's FrameStackObservation does (collect_stream checks every stack against the env's).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

PRIMARY_POLICIES = (
    "stage-2-dqn-vs-ppo/main-gtx1080/ddqn_default_1-1_s0/checkpoint_step950000.pt",
    "stage-3-reward-shaping/tuning-gtx1080/ddqn-lr0.0005-b64_default_1-1_s12/checkpoint_step650000.pt",
    "stage-3-reward-shaping/tuning-gtx1080/ddqn-lr0.0005-b64_default_1-1_s11/checkpoint_step750000.pt",
    "stage-2-dqn-vs-ppo/main-gtx1080/ppo_default_1-1_s0/checkpoint_step650240.zip",
    "stage-2-dqn-vs-ppo/main-gtx1080/ppo_default_1-1_s2/checkpoint_step800768.zip",
)
POLICY_EPS = 0.2
MAX_EPISODE_STEPS = 1000
STREAM_STEPS = 5000
N_RANDOM_STREAMS = 5
VAL_EVERY = 10
FRAME_FIELDS = ("action", "x", "screen_x", "y", "airborne", "xvel", "yvel")
ALLOWED_LEVELS = ("1-1", "1-2")  # 5-1 and 6-1 are reserved for the final test


def streams(dataset: str, runs: str | Path, policies=None) -> list[dict]:
    """The fixed stream list of "1-1" (training + validation) or "1-2" (measurement only)."""
    if dataset == "1-2":
        return [{"name": "random", "level": "1-2", "checkpoint": None, "eps": 1.0, "steps": STREAM_STEPS, "seed": 200}]
    out = [{"name": f"random{i}", "level": "1-1", "checkpoint": None, "eps": 1.0, "steps": STREAM_STEPS, "seed": i}
           for i in range(N_RANDOM_STREAMS)]
    out += [{"name": f"policy{i}", "level": "1-1", "checkpoint": str(Path(runs) / p), "eps": POLICY_EPS,
             "steps": STREAM_STEPS, "seed": 100 + i} for i, p in enumerate(policies or PRIMARY_POLICIES)]
    return out


def ram_fields(env, info: dict) -> dict:
    ram = env.unwrapped.ram
    return {"x": int(info["x_pos"]), "screen_x": (int(ram[0x86]) - int(ram[0x71C])) & 255, "y": int(info["y_pos"]),
            "airborne": int(ram[0x1D] != 0),  # player "float state": 0 = standing on something
            "xvel": (int(ram[0x57]) + 128) % 256 - 128, "yvel": (int(ram[0x9F]) + 128) % 256 - 128}


def collect_stream(spec: dict) -> dict:
    """Play one stream (module-level, so it can run in a worker process)."""
    import torch

    from baseline_ddqn.env import make_env
    from generalization.loaders import load_checkpoint

    if spec["level"] not in ALLOWED_LEVELS:
        raise ValueError(f"level {spec['level']} is not allowed here")
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    pol = load_checkpoint(spec["checkpoint"], "cpu") if spec["checkpoint"] else None
    rng = np.random.default_rng([spec["seed"], 0xB2])
    env = make_env(level=spec["level"], seed=spec["seed"])
    n_actions = int(env.action_space.n)
    frames, rec, eps, left = [], {k: [] for k in FRAME_FIELDS}, [], int(spec["steps"])
    while left > 0:
        obs, info = env.reset()
        start, t, done, flag = len(frames), 0, False, False
        while True:
            frames.append(np.array(obs[-1]))
            for k, v in ram_fields(env, info).items():
                rec[k].append(v)
            want = np.stack([frames[start + max(0, t - 3 + i)] for i in range(4)])
            if not np.array_equal(want, np.asarray(obs)):
                raise RuntimeError(f"stack rebuilt from frames differs from the env's at t={t}")
            if done or t >= MAX_EPISODE_STEPS or left <= 0:
                rec["action"].append(-1)
                break
            a = (int(rng.integers(n_actions)) if pol is None or rng.random() < spec["eps"] else int(pol(obs)))
            rec["action"].append(a)
            obs, _, terminated, truncated, info = env.step(a)
            flag = flag or bool(info.get("flag_get", False))
            done = bool(terminated or truncated or flag)
            t, left = t + 1, left - 1
        eps.append((t, int(flag)))
    env.close()
    return {"spec": spec, "frames": np.stack(frames), "rec": {k: np.array(v, np.int32) for k, v in rec.items()},
            "episodes": eps, "seconds": round(time.perf_counter() - t0, 1)}


def save_dataset(out: Path, results: list[dict]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    frames = np.concatenate([r["frames"] for r in results])
    rec = {k: np.concatenate([r["rec"][k] for r in results]) for k in FRAME_FIELDS}
    ep_steps, ep_stream, ep_val, ep_flag = [], [], [], []
    for s, r in enumerate(results):
        for t, flag in r["episodes"]:
            ep_steps.append(t)
            ep_stream.append(s)
            ep_val.append(len(ep_val) % VAL_EVERY == VAL_EVERY - 1)
            ep_flag.append(flag)
    ep_steps, ep_stream, ep_val = np.array(ep_steps), np.array(ep_stream), np.array(ep_val)
    ep_start = np.concatenate([[0], np.cumsum(ep_steps + 1)[:-1]])
    episode = np.repeat(np.arange(len(ep_steps)), ep_steps + 1)
    assert len(episode) == len(frames)
    np.save(out / "frames.npy", frames)
    np.savez(out / "index.npz", **rec, episode=episode, t=np.arange(len(frames)) - ep_start[episode],
             ep_start=ep_start, ep_steps=ep_steps, ep_stream=ep_stream, ep_val=ep_val, ep_flag=np.array(ep_flag))
    max_x = np.array([rec["x"][a:a + n + 1].max() for a, n in zip(ep_start, ep_steps)])

    def coverage(x: np.ndarray) -> dict:
        edges = np.arange(0, 3501, 250)
        h, _ = np.histogram(x, edges)
        return {f"{lo}-{lo + 250}": int(c) for lo, c in zip(edges[:-1], h)}

    is_random = np.array([r["spec"]["checkpoint"] is None for r in results])[ep_stream][episode]
    meta = {"transitions": int(ep_steps.sum()), "frames": len(frames), "episodes": len(ep_steps),
            "val_episodes": int(ep_val.sum()), "val_transitions": int(ep_steps[ep_val].sum()),
            "flags": int(np.sum(ep_flag)), "unique_frames": len({f.tobytes() for f in frames}),
            "frames_by_x": {"random": coverage(rec["x"][is_random]), "policies": coverage(rec["x"][~is_random])},
            "x_max": int(rec["x"].max()),
            "streams": [{**r["spec"], "episodes": len(r["episodes"]), "seconds": r["seconds"],
                         "max_x_mean": round(float(max_x[ep_stream == s].mean()), 1),
                         "max_x_max": int(max_x[ep_stream == s].max())} for s, r in enumerate(results)]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


class Dataset:
    """A dataset folder on a torch device. Indices are frame indices (= observations)."""

    def __init__(self, folder: str | Path, device="cpu") -> None:
        import torch

        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        self.index = dict(np.load(self.folder / "index.npz"))
        self.device = torch.device(device)
        self.frames = torch.from_numpy(np.load(self.folder / "frames.npy")).to(self.device)
        ep = self.index["episode"]

        def to(a):
            return torch.from_numpy(np.asarray(a, np.int64)).to(self.device)

        self.first = to(self.index["ep_start"][ep])
        self.last = to((self.index["ep_start"] + self.index["ep_steps"])[ep])
        self.action = to(self.index["action"])
        self.is_val = self.index["ep_val"][ep].astype(bool)

    def obs_indices(self, split: str) -> np.ndarray:
        """All observations of "train", "val" or "all"."""
        return np.flatnonzero({"train": ~self.is_val, "val": self.is_val, "all": np.ones_like(self.is_val)}[split])

    def transition_indices(self, split: str) -> np.ndarray:
        """Observations with at least one action after them."""
        i = self.obs_indices(split)
        return i[self.index["action"][i] >= 0]

    def stacks(self, i):
        """Frame indices (tensor of any shape) -> (..., 4, 84, 84) floats in [0, 1]."""
        import torch

        off = torch.arange(-3, 1, device=self.device)
        j = torch.maximum(i[..., None] + off, self.first[i][..., None])
        return self.frames[j].float().div_(255.0)

    def windows(self, i, k: int):
        """-> actions (B, k), index of the state after 1..k actions (B, k), valid mask (B, k).

        Past the end of the episode the mask is False (index and action are placeholders there).
        """
        import torch

        steps = torch.arange(k, device=self.device)
        last = self.last[i][:, None]
        nxt = i[:, None] + steps + 1
        act = self.action[torch.minimum(i[:, None] + steps, last)].clamp(min=0)
        return act, torch.minimum(nxt, last), nxt <= last
