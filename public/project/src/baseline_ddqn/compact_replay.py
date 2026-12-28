"""Compact replay buffer for the DDQN baseline: each game frame is stored once.

Drop-in for `baseline_ddqn.agent.ReplayBuffer`, which `DDQNAgent` used before: same constructor, `add()`,
`sample()`, `len()`, `pos` and `size`, and the same single call on the shared numpy Generator per
`sample()`. So a run with this buffer draws the same batches, bit for bit, as a run with the
original (checked by `compact_replay_check.py`).

Why: a state is a stack of k frames, and consecutive transitions share k-1 of them. The original
stores k+1 frames per transition (35 KB, 3.5 GB at 100k transitions). This one stores the newest
frame of `next_state` once per transition, plus the whole state stack only at the first transition
of an episode: about 7 KB per transition, 0.71 GB at 100k.

How:
- A transition continues the previous one when its `state` equals the previous `next_state`.
  The comparison is exact, so nothing is assumed about wrappers or reset padding.
- For transition t of an episode whose first transition is s, the state is the last k frames of
  `starts[s] + frame[s], ..., frame[t-1]`, and `next_state` is `state[1:] + frame[t]`.
- Frames live in a ring of capacity + k slots, so the k frames before the oldest live transition
  are still there. Episode-start stacks are dropped once no live transition needs them.
- Frame storage is allocated in chunks as it fills, like the original.

n-step returns (agent DDQNConfig.n_step > 1, train.py --n-step; course L09 "Multi-step control"):
sample_nstep() draws the same indices as sample() (the same single rng.integers call) and builds the
n-step target inputs from the transitions already stored after the sampled one, so nothing extra is
stored, add() is unchanged and snapshots are unchanged. For a sampled transition t it walks
t, t+1, ..., t+m-1 with m <= n and stops early at (a) a terminated transition (no bootstrap), (b) the
end of the episode's stored transitions (a truncation or the next episode: bootstrap from the last
stored next_state), or (c) the newest stored transition (bootstrap from its next_state, so the most
recent transitions get a shorter return). Return: R = sum_j gamma^j r_{t+j}, discount gamma^m,
next_state = next_state of transition t+m-1. With n = 1 this is exactly sample()'s data with
discount gamma. All of t+1..t+m-1 are newer than t, so they are live whenever t is.

Extra channels (extra=E > 0; obs_type "pixram", baseline_ddqn/pixram.py; extra=0 is the default and runs
exactly the code above): the last E channels of a state are NOT a frame stack (the RAM plane), so a state
is k = C - E stacked frames + E extra channels. The shift check covers the k frames only. Per transition
t the buffer also keeps next_state[k:] in a second ring with the same slots as the frames. The state of
transition t takes its extra channels from transition t-1's (its next_state = this state), or from the
episode-start stack at the first transition of an episode; next_state = state[1:k] + frame[t] + extra[t].
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch


class CompactReplayBuffer:
    CHUNK = 8192

    def __init__(self, capacity: int, state_shape: tuple[int, int, int], rng: np.random.Generator,
                 extra: int = 0) -> None:
        self.capacity = int(capacity)
        self.state_shape = tuple(state_shape)
        self.extra = int(extra)                           # trailing non-stacked channels (0 = none)
        if not 0 <= self.extra < self.state_shape[0]:
            raise ValueError(f"extra must be in [0, {self.state_shape[0]}), got {extra}")
        self.k = int(self.state_shape[0]) - self.extra
        self.frame_shape = tuple(self.state_shape[1:])
        self._extras: list[np.ndarray] = []               # extra > 0: chunks of (CHUNK, extra, H, W) uint8
        self.rng = rng
        self.n_frames = self.capacity + self.k            # ring of next_state[-1] frames
        self._frames: list[np.ndarray] = []               # chunks of (CHUNK, H, W) uint8
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.bool_)
        self.start_of = np.zeros(self.capacity, dtype=np.int64)  # episode's first transition (absolute)
        self._starts: dict[int, np.ndarray] = {}          # absolute index -> state stack at episode start
        self._start_keys: deque[int] = deque()
        self._prev_next: np.ndarray | None = None
        self._cur_start = 0
        self.n_added = 0                                  # transitions added so far (absolute index)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    # --- storage ---------------------------------------------------------------------------------
    def _frame_slot(self, t: int) -> tuple[int, int]:
        return divmod(t % self.n_frames, self.CHUNK)

    def _frame(self, t: int) -> np.ndarray:
        c, r = self._frame_slot(t)
        return self._frames[c][r]

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        state = np.asarray(state, dtype=np.uint8)
        next_state = np.asarray(next_state, dtype=np.uint8)
        k = self.k
        if not (np.array_equal(state[1:], next_state[:-1]) if not self.extra
                else np.array_equal(state[1:k], next_state[:k - 1])):
            raise ValueError("next_state is not state shifted by one frame; frame-stack assumption broken")
        t = self.n_added
        if self._prev_next is None or not np.array_equal(state, self._prev_next):
            self._cur_start = t
            self._starts[t] = state.copy()
            self._start_keys.append(t)
        c, r = self._frame_slot(t)
        while c >= len(self._frames):  # grow lazily
            n = min(self.CHUNK, self.n_frames - len(self._frames) * self.CHUNK)
            self._frames.append(np.zeros((n, *self.frame_shape), dtype=np.uint8))
            if self.extra:
                self._extras.append(np.zeros((n, self.extra, *self.frame_shape), dtype=np.uint8))
        if self.extra:
            self._frames[c][r] = next_state[k - 1]
            self._extras[c][r] = next_state[k:]
        else:
            self._frames[c][r] = next_state[-1]
        self.start_of[self.pos] = self._cur_start
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self._prev_next = next_state.copy()
        self.n_added = t + 1
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        # drop episode-start stacks that no live transition needs any more
        need = int(self.start_of[(self.n_added - self.size) % self.capacity])
        while self._start_keys and self._start_keys[0] < need:
            del self._starts[self._start_keys.popleft()]

    # --- reading ---------------------------------------------------------------------------------
    def _abs(self, slot: int) -> int:
        """Absolute index of the transition stored in `slot`."""
        n = self.n_added
        return n - 1 - ((n - 1 - slot) % self.capacity)

    def _state_into(self, t: int, out: np.ndarray) -> None:
        s = int(self.start_of[t % self.capacity])
        j, k = t - s, self.k
        if j >= k:
            for m in range(k):
                out[m] = self._frame(t - k + m)
        else:
            out[:k - j] = self._starts[s][j:k]  # [j:] when extra == 0
            for m in range(j):
                out[k - j + m] = self._frame(s + m)
        if self.extra:
            out[k:] = self._starts[s][k:] if j == 0 else self._extra(t - 1)

    def _extra(self, t: int) -> np.ndarray:
        c, r = self._frame_slot(t)
        return self._extras[c][r]

    def _next_of(self, state: np.ndarray, t: int) -> np.ndarray:
        """next_state of transition t from its state (extra > 0)."""
        k = self.k
        return np.concatenate([state[1:k], self._frame(t)[None], self._extra(t)], axis=0)

    def get(self, slot: int) -> tuple[np.ndarray, np.ndarray]:
        """(state, next_state) stored in `slot` (for checks)."""
        t = self._abs(slot)
        state = np.empty(self.state_shape, dtype=np.uint8)
        self._state_into(t, state)
        if self.extra:
            return state, self._next_of(state, t)
        return state, np.concatenate([state[1:], self._frame(t)[None]], axis=0)

    def sample(self, batch_size: int, device: torch.device):
        idx = self.rng.integers(0, self.size, size=batch_size)
        states = np.empty((batch_size, *self.state_shape), dtype=np.uint8)
        if self.extra:
            next_states = np.empty((batch_size, *self.state_shape), dtype=np.uint8)
            for j, i in enumerate(idx):
                t = self._abs(int(i))
                self._state_into(t, states[j])
                next_states[j] = self._next_of(states[j], t)
        else:
            nframes = np.empty((batch_size, *self.frame_shape), dtype=np.uint8)
            for j, i in enumerate(idx):
                t = self._abs(int(i))
                self._state_into(t, states[j])
                nframes[j] = self._frame(t)
            next_states = np.concatenate([states[:, 1:], nframes[:, None]], axis=1)
        to = lambda a: torch.from_numpy(a).to(device, non_blocking=True)  # noqa: E731
        return to(states), to(next_states), to(self.actions[idx]), to(self.rewards[idx]), to(self.dones[idx])

    # --- n-step returns (L09) --------------------------------------------------------------------
    def nstep_targets(self, t0: np.ndarray, n: int, gamma: float):
        """For absolute indices t0 of live transitions: (returns float64, discounts float64,
        terminated bool, last absolute index) of the n-step target, as described in the module
        docstring."""
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        t0 = np.asarray(t0, dtype=np.int64)
        cap = self.capacity
        start0 = self.start_of[t0 % cap]
        ret = np.zeros(t0.shape, dtype=np.float64)
        disc = np.ones(t0.shape, dtype=np.float64)
        terminated = np.zeros(t0.shape, dtype=np.bool_)
        last = t0.copy()
        active = np.ones(t0.shape, dtype=np.bool_)
        for j in range(n):
            tj = t0 + j
            if j:  # continue only into a stored transition of the same episode
                active &= (tj < self.n_added) & (self.start_of[tj % cap] == start0)
                if not active.any():
                    break
            slot = tj % cap
            ret[active] += disc[active] * self.rewards[slot[active]]
            disc[active] *= gamma
            last[active] = tj[active]
            ended = active & self.dones[slot]
            terminated |= ended
            active &= ~ended
        return ret, disc, terminated, last

    def sample_nstep(self, batch_size: int, device: torch.device, n: int, gamma: float):
        """sample() with n-step returns: (states, next_states, actions, returns, terminated, discounts).

        The same single rng.integers call as sample(), so the same slots are drawn; returns and
        discounts are float32 (the target is computed in float32, as the one-step one)."""
        idx = self.rng.integers(0, self.size, size=batch_size)
        t0 = np.array([self._abs(int(i)) for i in idx], dtype=np.int64)
        ret, disc, terminated, last = self.nstep_targets(t0, n, gamma)
        states = np.empty((batch_size, *self.state_shape), dtype=np.uint8)
        next_states = np.empty((batch_size, *self.state_shape), dtype=np.uint8)
        tmp = np.empty(self.state_shape, dtype=np.uint8)
        for j in range(batch_size):
            t, tl = int(t0[j]), int(last[j])
            self._state_into(t, states[j])
            if tl == t:
                src = states[j]
            else:
                self._state_into(tl, tmp)
                src = tmp
            if self.extra:
                next_states[j] = self._next_of(src, tl)
            else:
                next_states[j, :-1] = src[1:]
                next_states[j, -1] = self._frame(tl)
        to = lambda a: torch.from_numpy(a).to(device, non_blocking=True)  # noqa: E731
        return (to(states), to(next_states), to(self.actions[idx]), to(ret.astype(np.float32)), to(terminated),
                to(disc.astype(np.float32)))

    def nbytes(self) -> int:
        """Bytes held in numpy arrays (frames, episode-start stacks, per-transition fields)."""
        return (sum(f.nbytes for f in self._frames) + sum(f.nbytes for f in self._extras)
                + sum(s.nbytes for s in self._starts.values())
                + self.actions.nbytes + self.rewards.nbytes + self.dones.nbytes + self.start_of.nbytes)

    # --- snapshot (resume): the interface of PR #7's ReplayBuffer (meta / save / load) ------------
    # A snapshot holds everything add() and sample() read, so a loaded buffer continues bit for bit.
    # The sampling RNG is not saved here: it is the agent's Generator, restored in place by
    # DDQNAgent.load_state_dict(), and this buffer holds that same object.
    def meta(self) -> dict:
        return {"kind": "compact", "capacity": self.capacity, "state_shape": list(self.state_shape),
                "chunk": self.CHUNK, "pos": self.pos, "size": self.size, "n_added": self.n_added,
                "cur_start": self._cur_start, "n_chunks": len(self._frames),
                "n_starts": len(self._start_keys), "has_prev_next": self._prev_next is not None,
                **({"extra": self.extra} if self.extra else {})}

    def save(self, folder) -> dict:
        """Write the buffer as plain .npy files (uint8 frames, no pickle) into `folder`, fsync'ed."""
        from pathlib import Path

        from mario_common.snapshot import save_npy

        folder = Path(folder)
        save_npy(folder / "replay_actions.npy", self.actions)
        save_npy(folder / "replay_rewards.npy", self.rewards)
        save_npy(folder / "replay_dones.npy", self.dones)
        save_npy(folder / "replay_start_of.npy", self.start_of)
        keys = np.array(list(self._start_keys), dtype=np.int64)
        stacks = (np.stack([self._starts[int(t)] for t in keys]) if len(keys)
                  else np.zeros((0, *self.state_shape), dtype=np.uint8))
        save_npy(folder / "replay_start_keys.npy", keys)
        save_npy(folder / "replay_start_stacks.npy", stacks)
        if self._prev_next is not None:
            save_npy(folder / "replay_prev_next.npy", self._prev_next)
        for c, f in enumerate(self._frames):
            save_npy(folder / f"replay_frames_{c:03d}.npy", f)
        for c, f in enumerate(self._extras):
            save_npy(folder / f"replay_extras_{c:03d}.npy", f)
        return self.meta()

    def load(self, folder, meta: dict) -> None:
        from pathlib import Path

        folder = Path(folder)
        if meta.get("kind") != "compact":
            raise ValueError("this snapshot holds the original ReplayBuffer, not a CompactReplayBuffer; "
                             "resume with the buffer the run started with")
        if (meta["capacity"], tuple(meta["state_shape"]), meta["chunk"], meta.get("extra", 0)) != (
                self.capacity, self.state_shape, self.CHUNK, self.extra):
            raise ValueError(f"replay buffer layout differs: snapshot {meta}, now {self.meta()}")
        load = lambda name: np.load(folder / name, allow_pickle=False)  # noqa: E731
        self.actions = load("replay_actions.npy")
        self.rewards = load("replay_rewards.npy")
        self.dones = load("replay_dones.npy")
        self.start_of = load("replay_start_of.npy")
        keys, stacks = load("replay_start_keys.npy"), load("replay_start_stacks.npy")
        self._start_keys = deque(int(t) for t in keys)
        self._starts = {int(t): stacks[i] for i, t in enumerate(keys)}
        self._prev_next = load("replay_prev_next.npy") if meta["has_prev_next"] else None
        self._frames = [load(f"replay_frames_{c:03d}.npy") for c in range(meta["n_chunks"])]
        self._extras = ([load(f"replay_extras_{c:03d}.npy") for c in range(meta["n_chunks"])]
                        if self.extra else [])
        self.pos, self.size = int(meta["pos"]), int(meta["size"])
        self.n_added, self._cur_start = int(meta["n_added"]), int(meta["cur_start"])
        if len(self._start_keys) != meta["n_starts"]:
            raise ValueError("replay snapshot is incomplete (episode-start stacks)")
