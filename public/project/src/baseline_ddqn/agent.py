"""The tutorial's Double-DQN agent ("Mario"), with a plain numpy replay buffer.

Kept exactly as in the tutorial:
- epsilon-greedy; epsilon starts at 1.0, is multiplied by 0.99999975 after every act(), floor 0.1
- replay buffer of 100k transitions, uniform sampling, batch 32
- TD estimate  Q_online(s, a)
- TD target    r + (1 - done) * gamma * Q_target(s', argmax_a Q_online(s', a))   (Double DQN)
- SmoothL1 loss, Adam lr 2.5e-4, gamma 0.9
- burnin 1e4 steps before learning, learn every 3 steps, sync target every 1e4 steps
- step order: act() (increments the step counter) -> env.step -> cache() -> learn()

Differences:
- `done` in the target is gymnasium's `terminated` only. A truncation (time limit, or our
  --max-steps-per-episode cap) is not a real end of the game, so it still bootstraps.
- learn() also waits until the buffer holds at least one batch (only matters for tiny burnin).
- A dedicated numpy Generator (seeded) replaces the global np.random of the tutorial.
- learn() does no device->host sync (perf PLAN A7): loss and mean Q stay on the device and are
  summed in float64 there; train.py reads the per-episode means once with pop_learn_stats().
  The only sync per agent step is the argmax .item() in greedy_action(), which act() needs.

Stage-2 option (off by default, so stage-1 runs replay bit for bit):
- eps_schedule="linear": epsilon falls linearly from eps_start to eps_min over the first
  eps_linear_steps agent steps, then stays at eps_min (SB3 DQN's exploration_fraction schedule).
  The default "exp" is the tutorial's multiplicative decay.

Stage-6 option (off by default: `augment` is None and learn() is unchanged):
- agent.augment = baseline_ddqn.augment.RandomShift(...) (train.py --aug shift): learn() shifts the
  sampled s and s' with independent draws from the augmentation's own torch.Generator. The
  replay buffer, its sampling RNG and DDQNConfig are untouched, so it works with either buffer.

Course L09 DQN upgrades (off by default: n_step=1 and dueling=False leave learn(), the network and
DDQNConfig.to_dict() exactly as before, so default runs, checkpoints and resume hashes are unchanged):
- n_step=N > 1 (train.py --n-step N): multi-step Double-DQN target
      R_t^(m) + (1 - terminated) * gamma^m * Q_target(s_{t+m}, argmax_a Q_online(s_{t+m}, a)),  m <= N,
  built by CompactReplayBuffer.sample_nstep() from the stored transitions (see compact_replay.py).
- dueling=True (train.py --dueling): MarioNet with the dueling head (net.py).

Stage-7 option (off by default, same rule): obs_type="grid" (train.py --obs-type grid) records that the
states are object grids (object_grid); the network follows from state_dim.
J17 option (same rule): obs_type="pixram" (train.py --obs-type pixram): 4 frames + 1 RAM plane (pixram.py);
the network takes 5 input channels (from state_dim), the replay buffer keeps the plane as an extra channel.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from .compact_replay import CompactReplayBuffer
from .net import MarioNet
from .pixram import PIXRAM_EXTRA


@dataclass
class DDQNConfig:
    gamma: float = 0.9
    lr: float = 2.5e-4
    batch_size: int = 32
    buffer_size: int = 100_000
    burnin: int = 10_000
    learn_every: int = 3
    sync_every: int = 10_000
    eps_start: float = 1.0
    eps_decay: float = 0.99999975
    eps_min: float = 0.1
    eps_schedule: str = "exp"   # "exp" (tutorial: eps *= eps_decay per step) | "linear"
    eps_linear_steps: int = 0   # linear only: steps from eps_start to eps_min
    fast_layers: bool = False
    fused_adam: bool = False  # Alon: fused Adam helps on AMD; off by default (tutorial = plain Adam)
    n_step: int = 1           # L09 multi-step target; 1 = the tutorial's one-step target
    dueling: bool = False     # L09 dueling head; False = the tutorial's single Q head
    obs_type: str = "pixels"  # stage 7: "pixels" | "grid" | J17 "pixram" (recorded; the net follows from state_dim)
    goals: str = "none"       # separate goals (goals.py): "none" | "split" | "danger" | "random"
    goal_gammas: str = ""     # split: one discount per goal
    danger_k: int = 0         # danger / random: look this many decisions ahead
    helper_weight: float = 0.0
    encoder: str = ""         # SHA256 of the frozen encoder file (train.py --encoder); "" = the normal network
    td_loss: str = "smooth_l1"   # "smooth_l1" | "mse": the mean of a rare, large value is only learned with mse

    def to_dict(self) -> dict:
        # the L09 fields are left out while at their default, so a default run writes the same config
        # (summary.json, checkpoints, snapshot check, resume hash) as the code before them
        return {k: v for k, v in asdict(self).items() if not (k in UPGRADE_DEFAULTS and v == UPGRADE_DEFAULTS[k])}


UPGRADE_DEFAULTS = {"n_step": 1, "dueling": False, "obs_type": "pixels", "goals": "none", "goal_gammas": "",
                    "danger_k": 0, "helper_weight": 0.0, "td_loss": "smooth_l1", "encoder": ""}


class ReplayBuffer:
    """Uniform replay of (s, a, r, s', done) with uint8 frame stacks, no torchrl dependency.

    Memory trick: with frame stacking, s'[:-1] == s[1:], so we store s (k frames) plus only the
    newest frame of s'. That is ~5 frames x 84 x 84 = 35 KB per transition (3.5 GB at 100k)
    instead of 8 frames. cache() checks the identity, so a wrapper change cannot silently
    corrupt the data. Storage is allocated in chunks as it fills, so a short run uses little RAM.
    """

    CHUNK = 8192

    def __init__(self, capacity: int, state_shape: tuple[int, int, int], rng: np.random.Generator) -> None:
        self.capacity = int(capacity)
        self.state_shape = tuple(state_shape)
        self.rng = rng
        self._states: list[np.ndarray] = []      # chunks of (CHUNK, k, H, W) uint8
        self._next_frames: list[np.ndarray] = []  # chunks of (CHUNK, H, W) uint8
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.bool_)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def _slot(self, i: int) -> tuple[int, int]:
        return divmod(i, self.CHUNK)

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        state = np.asarray(state, dtype=np.uint8)
        next_state = np.asarray(next_state, dtype=np.uint8)
        if not np.array_equal(state[1:], next_state[:-1]):
            raise ValueError("next_state is not state shifted by one frame; frame-stack assumption broken")
        c, k = self._slot(self.pos)
        while c >= len(self._states):  # grow lazily
            n = min(self.CHUNK, self.capacity - len(self._states) * self.CHUNK)
            self._states.append(np.zeros((n, *self.state_shape), dtype=np.uint8))
            self._next_frames.append(np.zeros((n, *self.state_shape[1:]), dtype=np.uint8))
        self._states[c][k] = state
        self._next_frames[c][k] = next_state[-1]
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        idx = self.rng.integers(0, self.size, size=batch_size)
        states = np.empty((batch_size, *self.state_shape), dtype=np.uint8)
        nframes = np.empty((batch_size, *self.state_shape[1:]), dtype=np.uint8)
        for j, i in enumerate(idx):
            c, k = self._slot(int(i))
            states[j] = self._states[c][k]
            nframes[j] = self._next_frames[c][k]
        next_states = np.concatenate([states[:, 1:], nframes[:, None]], axis=1)
        to = lambda a: torch.from_numpy(a).to(device, non_blocking=True)  # noqa: E731
        return to(states), to(next_states), to(self.actions[idx]), to(self.rewards[idx]), to(self.dones[idx])

    # --- snapshot (resume) -----------------------------------------------------------------
    def meta(self) -> dict:
        return {"capacity": self.capacity, "state_shape": list(self.state_shape), "chunk": self.CHUNK,
                "pos": self.pos, "size": self.size, "n_chunks": len(self._states)}

    def save(self, folder) -> dict:
        """Write the buffer as plain .npy files (uint8 frames, no pickle) into `folder`, fsync'ed.

        The sampling RNG is NOT saved here: it is the agent's Generator (DDQNAgent.state_dict()).
        """
        from pathlib import Path

        from mario_common.snapshot import save_npy

        folder = Path(folder)
        save_npy(folder / "replay_actions.npy", self.actions)
        save_npy(folder / "replay_rewards.npy", self.rewards)
        save_npy(folder / "replay_dones.npy", self.dones)
        for c, (s, nf) in enumerate(zip(self._states, self._next_frames)):
            save_npy(folder / f"replay_states_{c:03d}.npy", s)
            save_npy(folder / f"replay_next_{c:03d}.npy", nf)
        return self.meta()

    def load(self, folder, meta: dict) -> None:
        from pathlib import Path

        folder = Path(folder)
        if (meta["capacity"], tuple(meta["state_shape"]), meta["chunk"]) != (self.capacity, self.state_shape,
                                                                             self.CHUNK):
            raise ValueError(f"replay buffer layout differs: snapshot {meta}, now {self.meta()}")
        self.actions = np.load(folder / "replay_actions.npy")
        self.rewards = np.load(folder / "replay_rewards.npy")
        self.dones = np.load(folder / "replay_dones.npy")
        self._states = [np.load(folder / f"replay_states_{c:03d}.npy") for c in range(meta["n_chunks"])]
        self._next_frames = [np.load(folder / f"replay_next_{c:03d}.npy") for c in range(meta["n_chunks"])]
        self.pos, self.size = int(meta["pos"]), int(meta["size"])


class DDQNAgent:
    def __init__(self, state_dim: tuple[int, int, int], n_actions: int, config: DDQNConfig,
                 device: torch.device, seed: int = 0) -> None:
        self.state_dim = tuple(state_dim)
        self.n_actions = int(n_actions)
        self.cfg = config
        self.device = device
        self.rng = np.random.default_rng(seed)
        if int(config.n_step) < 1:
            raise ValueError(f"n_step must be >= 1, got {config.n_step}")
        self.net = MarioNet(self.state_dim, self.n_actions, fast_layers=config.fast_layers,
                            dueling=config.dueling, code=bool(config.encoder)).float().to(device)
        adam_kwargs = {"fused": True} if (config.fused_adam and device.type == "cuda") else {}
        self.optimizer = torch.optim.Adam(self.net.online.parameters(), lr=config.lr, **adam_kwargs)
        self.loss_fn = {"smooth_l1": torch.nn.SmoothL1Loss, "mse": torch.nn.MSELoss}[config.td_loss]()
        # frame-once storage: the same batches as ReplayBuffer, byte for byte, in about a fifth of the
        # memory (compact_replay.py; checked by compact_replay_check.py)
        # obs_type "pixram" (J17): the last channel is the RAM plane, kept per transition, not as a stacked frame
        extra = {"extra": PIXRAM_EXTRA} if config.obs_type == "pixram" else {}
        self.memory = CompactReplayBuffer(config.buffer_size, self.state_dim, self.rng, **extra)
        if config.eps_schedule not in ("exp", "linear"):
            raise ValueError(f"eps_schedule must be 'exp' or 'linear', got {config.eps_schedule!r}")
        if config.eps_schedule == "linear" and config.eps_linear_steps < 1:
            raise ValueError("eps_schedule 'linear' needs eps_linear_steps >= 1")
        self.exploration_rate = config.eps_start
        self.curr_step = 0
        self.n_updates = 0
        self.n_syncs = 0
        self._stat_sums: torch.Tensor | None = None  # float64 [sum loss, sum q] on the device (A7)
        self._stat_n = 0
        self.augment = None  # stage 6 (--aug shift): callable on (B, C, H, W) batches; None = off

    # --- acting --------------------------------------------------------------------------
    def act(self, state: np.ndarray) -> int:
        if self.rng.random() < self.exploration_rate:  # EXPLORE
            action = int(self.rng.integers(self.n_actions))
        else:  # EXPLOIT
            action = self.greedy_action(state)
        self.curr_step += 1
        self.exploration_rate = self._next_epsilon()
        return action

    @torch.no_grad()
    def greedy_action(self, state: np.ndarray) -> int:
        """argmax_a Q_online(state, a). No exploration, no step counted (used by act() and evaluation)."""
        s = torch.from_numpy(np.asarray(state, dtype=np.uint8)).to(self.device).unsqueeze(0)
        return int(self.net(s, model="online").argmax(dim=1).item())

    def _next_epsilon(self) -> float:
        """Epsilon for the next act(), given that curr_step acts have been taken."""
        cfg = self.cfg
        if cfg.eps_schedule == "linear":
            frac = min(1.0, self.curr_step / cfg.eps_linear_steps)
            return cfg.eps_start + frac * (cfg.eps_min - cfg.eps_start)
        return max(cfg.eps_min, self.exploration_rate * cfg.eps_decay)  # tutorial

    def cache(self, state, next_state, action: int, reward: float, done: bool) -> None:
        self.memory.add(state, action, reward, next_state, done)

    # --- learning ------------------------------------------------------------------------
    def td_estimate(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q = self.net(state, model="online")
        return q.gather(1, action.view(-1, 1)).squeeze(1)  # Q_online(s, a)

    @torch.no_grad()
    def td_target(self, reward: torch.Tensor, next_state: torch.Tensor, done: torch.Tensor,
                  discount: torch.Tensor | None = None) -> torch.Tensor:
        """Double-DQN target. `discount` (n-step: gamma^m per sample) replaces gamma when given;
        None is the tutorial's one-step target, computed exactly as before."""
        best_action = self.net(next_state, model="online").argmax(dim=1, keepdim=True)
        next_q = self.net(next_state, model="target").gather(1, best_action).squeeze(1)
        if discount is None:
            return (reward + (1.0 - done.float()) * self.cfg.gamma * next_q).float()
        return (reward + (1.0 - done.float()) * discount * next_q).float()

    def update_q_online(self, td_est: torch.Tensor, td_tgt: torch.Tensor) -> torch.Tensor:
        """One Adam step on SmoothL1(td_est, td_tgt). Returns the loss as a detached 0-dim tensor
        on the agent's device (no host sync; float() it only when you need the number)."""
        loss = self.loss_fn(td_est, td_tgt)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return loss.detach()

    def sync_q_target(self) -> None:
        self.net.sync_target()
        self.n_syncs += 1

    def learn(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Returns (mean Q estimate, loss) as detached 0-dim device tensors, or (None, None) when no
        update happened this step.

        No host sync here (perf PLAN A7): both values are also added to float64 running sums on the
        device; pop_learn_stats() reads them once (one sync), e.g. at the end of an episode.
        """
        cfg = self.cfg
        if self.curr_step % cfg.sync_every == 0:
            self.sync_q_target()
        if self.curr_step < cfg.burnin or len(self.memory) < cfg.batch_size:
            return None, None
        if self.curr_step % cfg.learn_every != 0:
            return None, None
        discount = None
        if cfg.n_step > 1:  # L09 multi-step target (same sampled slots as sample(); see compact_replay.py)
            state, next_state, action, reward, done, discount = self.memory.sample_nstep(
                cfg.batch_size, self.device, cfg.n_step, cfg.gamma)
        else:
            state, next_state, action, reward, done = self.memory.sample(cfg.batch_size, self.device)
        if self.augment is not None:  # stage 6: DrQ, independent shifts for s and s'
            state = self.augment(state)
            next_state = self.augment(next_state)
        td_est = self.td_estimate(state, action)
        td_tgt = self.td_target(reward, next_state, done, discount)
        loss = self.update_q_online(td_est, td_tgt)
        q = td_est.detach().mean()  # float32 mean: the value the old td_est.mean().item() returned
        self.n_updates += 1
        self._accumulate(loss, q)
        return q, loss

    # --- logging without per-update syncs (perf PLAN A7) -----------------------------------
    def _accumulate(self, loss: torch.Tensor, q: torch.Tensor) -> None:
        if self._stat_sums is None:
            self._stat_sums = torch.zeros(2, dtype=torch.float64, device=loss.device)
        # float32 -> float64 is exact, so each term is the old per-update value
        self._stat_sums.add_(torch.stack((loss, q)).to(torch.float64))
        self._stat_n += 1

    def pop_learn_stats(self) -> tuple[float | None, float | None]:
        """(mean loss, mean Q estimate) over the updates since the last call, then reset the sums.

        (None, None) if there was no update. One device->host sync. Equals the old
        np.mean(list of per-update .item() floats) up to the float64 summation order (sequential
        here, pairwise in numpy): |relative difference| <= ~1e-13 for any episode length, far below
        the 6 significant digits written to metrics.csv.
        """
        if not self._stat_n:
            return None, None
        loss_sum, q_sum = self._stat_sums.tolist()
        n = self._stat_n
        self._stat_sums.zero_()
        self._stat_n = 0
        return loss_sum / n, q_sum / n

    # --- checkpoint ----------------------------------------------------------------------
    def checkpoint(self) -> dict:
        return {
            "model": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "exploration_rate": self.exploration_rate,
            "curr_step": self.curr_step,
            "n_updates": self.n_updates,
            "config": self.cfg.to_dict(),
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
        }

    def state_dict(self) -> dict:
        """Everything but the replay buffer's contents, for a resumable snapshot (train.py)."""
        return {
            "model": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "exploration_rate": self.exploration_rate,
            "curr_step": self.curr_step,
            "n_updates": self.n_updates,
            "n_syncs": self.n_syncs,
            "rng": self.rng.bit_generator.state,  # also the replay buffer's sampling RNG (same object)
            "config": self.cfg.to_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["config"] != self.cfg.to_dict():
            raise ValueError(f"agent config differs: snapshot {state['config']}, now {self.cfg.to_dict()}")
        self.net.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.exploration_rate = state["exploration_rate"]
        self.curr_step = state["curr_step"]
        self.n_updates = state["n_updates"]
        self.n_syncs = state["n_syncs"]
        self.rng.bit_generator.state = state["rng"]
