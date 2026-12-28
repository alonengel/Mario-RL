"""Load a trained checkpoint (DDQN .pt or SB3 PPO .zip) as a policy for mario_common.evaluate.

    pol = load_checkpoint("runs/.../checkpoint_final.pt", device)            # auto-detect by extension
    pol = load_ddqn(path, device)                                            # greedy argmax Q_online
    pol = load_ppo(path, device, deterministic=True)                         # model.predict(deterministic=True)
    pol = load_ppo(path, device, deterministic=False, sample_seed=1000)      # seeded sampling
    pol.begin_eval(seed)            # once before every evaluate() call (resets the per-episode RNG)
    evaluate(pol, ..., on_episode_start=pol.on_episode_start)

A LoadedPolicy is callable (obs (4, 84, 84) uint8 -> action index), so it is the `policy_fn`.
pol.obs_type says which env it needs: "pixels", "grid" (--obs-type grid: (4, 13, 16) object grids) or
"pixram" (--obs-type pixram: (5, 84, 84), the pixels + the RAM plane of baseline_ddqn.pixram).
Pass it to evaluate(obs_type=...) / make_env(obs_type=...). A checkpoint that records none is pixels.

DDQN (.pt, written by baseline_ddqn.train via DDQNAgent.checkpoint()):
- the network is rebuilt from the checkpoint itself: state_dim, n_actions and config["fast_layers"].
  fast_layers is ALSO inferred from the state_dict keys (BlockConv stores "online.0.conv.weight",
  the standard conv "online.0.weight"); a disagreement raises instead of loading garbage.
- a bare state_dict of MarioNet (no wrapper dict) is accepted too.
- loaded with torch.load(weights_only=True) (the checkpoint holds tensors, numbers, a config dict);
  if that fails, a full-pickle retry happens ONLY with --allow-unsafe-load (recorded in meta);
  by default the load fails with a clear error.
- policy: argmax Q_online, exactly DDQNAgent.greedy_action (the network divides uint8 by 255).

PPO (.zip, written by ppo_sb3.train via model.save()):
- PPO.load needs ppo_sb3.features / ppo_sb3.fast_cnn importable (the extractor class is pickled by
  reference), so public/project/src must be on sys.path (the wrapper script does that). The
  --fast-layers choice is part of the saved policy_kwargs, so it is restored automatically.
- the optimizer is irrelevant for evaluation; a "fused" flag in optimizer_kwargs (--fused-adam on
  the node) is dropped so a CUDA/ROCm-trained model loads on any device. learning_rate and
  clip_range are replaced by constants (no schedule objects need to unpickle).
- deterministic=True: model.predict(obs, deterministic=True), identical to ppo_sb3.train's eval.
- deterministic=False ("sampled"): the action is drawn from the policy's categorical distribution
  with a numpy Generator seeded with (sample_seed, SAMPLE_STREAM, episode), re-seeded at every
  episode start. So sampled evaluation is reproducible and paired across checkpoints and levels,
  and it never touches torch's global RNG (SB3's predict(deterministic=False) would). The draw is
  inverse-CDF on the float64 probabilities.

Reference policies (baseline_ddqn.baselines: random, always_right, always_right_jump) load through
make_reference(); "random" is re-seeded per episode the same way, so it is paired too.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from baseline_ddqn.env import ACTIONS

N_ACTIONS = len(ACTIONS)
SAMPLE_STREAM = 7_919  # extra key in the per-episode sampling seed: never equal to evaluate()'s stream
CHECKPOINT_EXTS = {".pt": "ddqn", ".pth": "ddqn", ".zip": "ppo"}


@dataclass
class LoadedPolicy:
    """A policy ready for mario_common.evaluate. Call it with an observation to get the action."""

    label: str
    path: str | None
    algo: str            # "ddqn" | "ppo" | "reference"
    mode: str            # "greedy" | "deterministic" | "sampled" | the reference policy's name
    act: Callable[[np.ndarray], int]
    meta: dict[str, Any] = field(default_factory=dict)
    _episode_rng_factory: Callable[[int], None] | None = None
    _episode: int = -1
    _seed: int = 0

    def __call__(self, obs: np.ndarray) -> int:
        return int(self.act(obs))

    def begin_eval(self, seed: int) -> None:
        """Call before each evaluate(): the next on_episode_start() is episode 0 of `seed`."""
        self._seed, self._episode = int(seed), -1

    def on_episode_start(self) -> None:
        """evaluate() calls this once per episode (after the random start), in episode order."""
        self._episode += 1
        if self._episode_rng_factory is not None:
            self._episode_rng_factory(self._episode)

    @property
    def obs_type(self) -> str:
        return self.meta.get("obs_type", "pixels")

    @property
    def train_step(self) -> int | None:
        return self.meta.get("train_step")


def default_label(path: Path) -> str:
    """<run folder>/<checkpoint stem>, e.g. ppo_basic_1-1_s0_pilot100k/checkpoint_final."""
    return f"{path.parent.name}/{path.stem}"


def resolve_checkpoint(path: str | Path) -> Path:
    """A checkpoint file, or a run folder -> its checkpoint_final.pt / checkpoint_final.zip."""
    p = Path(path)
    if p.is_dir():
        found = [p / f"checkpoint_final{ext}" for ext in (".pt", ".zip") if (p / f"checkpoint_final{ext}").is_file()]
        if len(found) != 1:
            raise FileNotFoundError(f"{p}: expected exactly one checkpoint_final.pt/.zip, found {len(found)}")
        return found[0].resolve()
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    return p.resolve()


def detect_algo(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext not in CHECKPOINT_EXTS:
        raise ValueError(f"{path}: unknown checkpoint type {ext!r} (expected {sorted(CHECKPOINT_EXTS)})")
    if ext == ".zip" and not zipfile.is_zipfile(path):
        raise ValueError(f"{path}: .zip but not a zip archive")
    return CHECKPOINT_EXTS[ext]


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu", ppo_mode: str = "deterministic",
                    sample_seed: int = 0, label: str | None = None,
                    allow_unsafe: bool = False) -> LoadedPolicy:
    """Auto-detect by extension: .pt/.pth -> load_ddqn, .zip -> load_ppo (ppo_mode deterministic|sampled)."""
    path = resolve_checkpoint(path)
    algo = detect_algo(path)
    if algo == "ddqn":
        return load_ddqn(path, device, label=label, allow_unsafe=allow_unsafe)
    if ppo_mode not in ("deterministic", "sampled"):
        raise ValueError(f"ppo_mode must be 'deterministic' or 'sampled', got {ppo_mode!r}")
    return load_ppo(path, device, deterministic=(ppo_mode == "deterministic"), sample_seed=sample_seed,
                    label=label)


OBS_SHAPES = {"pixels": (4, 84, 84), "grid": (4, 13, 16), "color": (12, 84, 84), "pixram": (5, 84, 84)}


def check_obs_type(path, obs_type: str, shape) -> str:
    """The recorded obs_type must match the network's input shape."""
    if OBS_SHAPES.get(obs_type) != tuple(shape):
        raise ValueError(f"{path}: obs_type {obs_type!r} but observations {tuple(shape)}; expected {OBS_SHAPES}")
    return obs_type


# --- DDQN ------------------------------------------------------------------------------------
def _torch_load(path: Path, device: torch.device, allow_unsafe: bool = False) -> tuple[Any, bool]:
    """Load with weights_only=True. A full-pickle retry (which can run arbitrary code from the file)
    happens only when explicitly allowed (--allow-unsafe-load); otherwise the error is raised."""
    try:
        return torch.load(path, map_location=device, weights_only=True), True
    except Exception as exc:  # noqa: BLE001
        if not allow_unsafe:
            raise RuntimeError(
                f"{path}: safe load (weights_only=True) failed: {exc}. If this file is a trusted team "
                "checkpoint, re-run with --allow-unsafe-load (full pickle, can execute code).") from exc
        return torch.load(path, map_location=device, weights_only=False), False


def load_ddqn(path: str | Path, device: torch.device | str = "cpu", label: str | None = None,
              allow_unsafe: bool = False) -> LoadedPolicy:
    """Rebuild MarioNet from a DDQN checkpoint; policy = argmax_a Q_online(obs, a)."""
    from baseline_ddqn.net import MarioNet

    path = resolve_checkpoint(path)
    device = torch.device(device)
    ckpt, weights_only = _torch_load(path, device, allow_unsafe=allow_unsafe)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        config = dict(ckpt.get("config") or {})
        state_dim = tuple(ckpt.get("state_dim") or (4, 84, 84))
        n_actions = ckpt.get("n_actions")
        train_step = ckpt.get("curr_step")
        extra = {k: ckpt.get(k) for k in ("exploration_rate", "n_updates") if k in ckpt}
    elif isinstance(ckpt, dict) and any(k.startswith("online.") for k in ckpt):
        state, config, state_dim, n_actions, train_step, extra = ckpt, {}, (4, 84, 84), None, None, {}
    else:
        raise ValueError(f"{path}: not a DDQN checkpoint (no 'model' entry and no MarioNet keys)")

    obs_type = check_obs_type(path, config.get("obs_type", "pixels"), state_dim)
    fast_from_keys = "online.0.conv.weight" in state
    if "fast_layers" in config and bool(config["fast_layers"]) != fast_from_keys:
        raise ValueError(f"{path}: config fast_layers={config['fast_layers']} but the weights are "
                         f"{'BlockConv' if fast_from_keys else 'standard conv'}")
    # dueling head (course L09, train.py --dueling): its weights are online.7.value.* / online.7.advantage.*
    dueling_from_keys = any(k.startswith("online.") and ".advantage." in k for k in state)
    if bool(config.get("dueling", False)) != dueling_from_keys:
        raise ValueError(f"{path}: config dueling={config.get('dueling', False)} but the weights "
                         f"{'have' if dueling_from_keys else 'do not have'} a dueling head")
    code_from_keys = "online.0.code_mean" in state  # train.py --encoder: the frozen code is inside the checkpoint
    if bool(config.get("encoder")) != code_from_keys:
        raise ValueError(f"{path}: config encoder={config.get('encoder')!r} but the weights "
                         f"{'have' if code_from_keys else 'do not have'} a frozen state code")
    # the last weight is the Q head's (or, dueling, the advantage stream's) output layer: n_actions rows
    head = [k for k in state if k.startswith("online.") and k.endswith(".weight")][-1]
    n_from_weights = int(state[head].shape[0])
    if n_actions is None:
        n_actions = n_from_weights
    if int(n_actions) != n_from_weights:
        raise ValueError(f"{path}: n_actions={n_actions} but the Q head has {n_from_weights} outputs")
    if int(n_actions) != N_ACTIONS:
        raise ValueError(f"{path}: trained with {n_actions} actions, make_env has {N_ACTIONS}")

    net = MarioNet(state_dim, int(n_actions), fast_layers=fast_from_keys, dueling=dueling_from_keys,
                   code=code_from_keys).float().to(device)
    net.load_state_dict(state)
    net.eval()

    @torch.no_grad()
    def act(obs: np.ndarray) -> int:
        s = torch.from_numpy(np.asarray(obs, dtype=np.uint8)).to(device).unsqueeze(0)
        return int(net(s, model="online").argmax(dim=1).item())

    meta = {"train_step": train_step, "fast_layers": fast_from_keys, "dueling": dueling_from_keys,
            "n_actions": int(n_actions), "obs_type": obs_type,
            "state_dim": list(state_dim), "weights_only_load": weights_only,
            "config": config, **extra}
    pol = LoadedPolicy(label or default_label(path), str(path), "ddqn", "greedy", act, meta)
    pol.net = net  # type: ignore[attr-defined]  (for tests)
    return pol


# --- PPO -------------------------------------------------------------------------------------
def _ppo_custom_objects(path: Path, device: torch.device) -> dict[str, Any]:
    """Constants for the schedules, and policy_kwargs without a fused optimizer."""
    from stable_baselines3.common.save_util import load_from_zip_file

    custom = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
    data, _, _ = load_from_zip_file(path, device=device, custom_objects=custom, load_data=True)
    pk = dict((data or {}).get("policy_kwargs") or {})
    if "optimizer_kwargs" in pk:
        ok = {k: v for k, v in dict(pk["optimizer_kwargs"]).items() if k != "fused"}
        pk["optimizer_kwargs"] = ok
    custom["policy_kwargs"] = pk
    return custom


def load_ppo(path: str | Path, device: torch.device | str = "cpu", deterministic: bool = True,
             sample_seed: int = 0, label: str | None = None) -> LoadedPolicy:
    """SB3 PPO .zip -> policy. deterministic=False samples with a per-episode seeded numpy Generator."""
    from stable_baselines3 import PPO

    path = resolve_checkpoint(path)
    device = torch.device(device)
    model = PPO.load(path, device=device, custom_objects=_ppo_custom_objects(path, device))
    policy = model.policy
    policy.set_training_mode(False)
    n = int(model.action_space.n)
    if n != N_ACTIONS:
        raise ValueError(f"{path}: trained with {n} actions, make_env has {N_ACTIONS}")
    obs_type = check_obs_type(path, getattr(model, "obs_type", "pixels"), model.observation_space.shape)

    extractor = type(policy.features_extractor).__name__
    meta = {"train_step": int(model.num_timesteps), "features_extractor": extractor,
            "fast_layers": extractor == "FastTutorialCNN", "n_actions": n, "obs_type": obs_type,
            "sb3_seed": getattr(model, "seed", None)}
    pol = LoadedPolicy(label or default_label(path), str(path), "ppo",
                       "deterministic" if deterministic else "sampled", lambda obs: 0, meta)
    pol.model = model  # type: ignore[attr-defined]

    if deterministic:
        def act(obs: np.ndarray) -> int:
            action, _ = model.predict(obs, deterministic=True)
            return int(action)
        pol.act = act
        return pol

    state = {"rng": np.random.default_rng([int(sample_seed), SAMPLE_STREAM, 0])}

    def new_episode(ep: int) -> None:
        # pol._seed is the evaluate() seed set by begin_eval; sample_seed offsets it (default 0)
        state["rng"] = np.random.default_rng([int(sample_seed) + pol._seed, SAMPLE_STREAM, ep])

    @torch.no_grad()
    def act_sampled(obs: np.ndarray) -> int:
        t, _ = policy.obs_to_tensor(np.asarray(obs))
        probs = policy.get_distribution(t).distribution.probs[0].double().cpu().numpy()
        cdf = np.cumsum(probs / probs.sum())
        return int(min(np.searchsorted(cdf, state["rng"].random(), side="right"), n - 1))

    pol.act = act_sampled
    pol._episode_rng_factory = new_episode
    pol.meta["sampling"] = ("inverse-CDF on float64 probs, rng = "
                            "np.random.default_rng([sample_seed + eval_seed, SAMPLE_STREAM, episode])")
    return pol


# --- reference policies ----------------------------------------------------------------------
def make_reference(name: str) -> LoadedPolicy:
    """random | always_right | always_right_jump (baseline_ddqn.baselines), as a LoadedPolicy."""
    from baseline_ddqn.baselines import POLICIES, make_policy

    if name not in POLICIES:
        raise ValueError(f"unknown reference policy {name!r}; choose from {POLICIES}")
    pol = LoadedPolicy(f"reference/{name}", None, "reference", name, lambda obs: 0, {"train_step": None})
    if name == "random":
        state = {"rng": np.random.default_rng(0)}

        def new_episode(ep: int) -> None:
            state["rng"] = np.random.default_rng([pol._seed, SAMPLE_STREAM, ep])

        pol.act = lambda obs: int(state["rng"].integers(N_ACTIONS))
        pol._episode_rng_factory = new_episode
    else:
        p = make_policy(name)
        pol.act = p.act
    return pol
