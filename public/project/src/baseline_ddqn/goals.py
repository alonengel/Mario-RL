"""Separate goals for the DDQN (train.py --goals; off by default, then nothing here is used).

The env's reward per decision is a clipped sum. shaping.rewards books every part of it, the clipping too, so
    danger = death,  way = progress + time + completion,  score = score + coins + powerup,  clip = what the clipping took
add up to the reward exactly.

--goals split       one value per goal. Q(s, a) = sum_k Q_k(s, a); the agent presses the best sum. Every goal learns from the SAME
                    next action, the best sum (Juozapaitis et al. 2019); a goal that learns from its own best action can make
                    the sum arbitrarily bad. --goal-gammas gives each goal its own discount.
--goals danger      the usual agent plus a helper that predicts "dead within --danger-k decisions" for the pressed choice. It shares the
                    convolutions and never chooses a button. Loss = DDQN loss + --helper-weight * cross-entropy.
--goals random      the control: the same helper, but its yes/no answer is a fixed random function of the map k decisions later,
                    with the same share of "yes" as danger had at the end of the burn-in.

Networks: the split head is the dueling head with K outputs per stream instead of 1, so it has the same hidden layers as the baseline. Because it is
linear in the last layer, the sum of the goals IS an ordinary dueling network: checkpoint() stores that one under "model", so
every scorer reads it unchanged, and the separate goals under "goals".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .agent import DDQNAgent
from .compact_replay import CompactReplayBuffer

GOALS = ("danger", "way", "score", "clip")
PARTS = {"danger": ("death",), "way": ("progress", "time", "completion"), "score": ("score", "coins", "powerup"),
         "clip": ("clip",)}
MODES = ("none", "split", "danger", "random")


class PartsMeter:
    """Per decision: what each goal got, from the running sums in info["shaped_components"]."""

    def __init__(self) -> None:
        self.last: dict[str, float] = {}

    def begin(self, info: dict) -> None:
        self.last = dict(info["shaped_components"])

    def step(self, info: dict) -> tuple[np.ndarray, bool]:
        now = info["shaped_components"]
        d = {k: now[k] - self.last[k] for k in now}
        self.last = dict(now)
        return np.array([sum(d[p] for p in PARTS[g]) for g in GOALS], dtype=np.float64), d["death"] != 0.0


class GoalReplay(CompactReplayBuffer):
    """The same buffer and the same random draws, plus the goals' parts and a death mark per transition."""

    def __init__(self, capacity, state_shape, rng) -> None:
        super().__init__(capacity, state_shape, rng)
        self.parts = np.zeros((self.capacity, len(GOALS)), dtype=np.float32)
        self.deaths = np.zeros(self.capacity, dtype=np.bool_)
        self.last_t0: np.ndarray | None = None     # absolute indices of the last sampled batch

    def add_parts(self, parts: np.ndarray, death: bool) -> None:
        slot = (self.pos - 1) % self.capacity      # the transition add() just stored
        self.parts[slot] = parts
        self.deaths[slot] = death

    def nstep_targets(self, t0, n, gamma):
        self.last_t0 = np.asarray(t0, dtype=np.int64)
        return super().nstep_targets(t0, n, gamma)

    def goal_returns(self, t0: np.ndarray, n: int, gammas) -> tuple[np.ndarray, np.ndarray]:
        """(returns, discounts), both (B, K): nstep_targets once per goal, with that goal's part and gamma."""
        total, ret, disc = self.rewards, [], []
        try:
            for k, g in enumerate(gammas):
                self.rewards = self.parts[:, k]
                r, d, _, _ = super().nstep_targets(t0, n, g)
                ret.append(r)
                disc.append(d)
        finally:
            self.rewards = total
        return np.stack(ret, 1), np.stack(disc, 1)

    def dead_within(self, t0: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(died in one of the decisions t0 .. t0+k-1, known). Unknown: the episode is still going and fewer than k decisions are stored."""
        t0 = np.asarray(t0, dtype=np.int64)
        start0 = self.start_of[t0 % self.capacity]
        dead, known = np.zeros(t0.shape, bool), np.ones(t0.shape, bool)
        active = np.ones(t0.shape, bool)
        for j in range(k):
            tj = t0 + j
            beyond = active & (tj >= self.n_added)
            known &= ~beyond
            active &= ~beyond
            active &= self.start_of[tj % self.capacity] == start0      # the episode ended before: alive for good
            dead |= active & self.deaths[tj % self.capacity]
            active &= ~dead
        return dead, known | dead

    def map_after(self, t0: np.ndarray, k: int) -> np.ndarray:
        """The newest frame after k decisions (or the episode's last one, or the newest stored one)."""
        out = np.empty((len(t0), *self.frame_shape), dtype=np.uint8)
        for i, t in enumerate(np.asarray(t0, dtype=np.int64)):
            last = int(t)
            for j in range(1, k):
                if t + j >= self.n_added or self.start_of[(t + j) % self.capacity] != self.start_of[t % self.capacity]:
                    break
                last = int(t) + j
            out[i] = self._frame(last)
        return out

    def save(self, folder) -> dict:
        from mario_common.snapshot import save_npy

        save_npy(Path(folder) / "replay_parts.npy", self.parts)
        save_npy(Path(folder) / "replay_deaths.npy", self.deaths)
        return super().save(folder)

    def load(self, folder, meta) -> None:
        super().load(folder, meta)
        self.parts = np.load(Path(folder) / "replay_parts.npy", allow_pickle=False)
        self.deaths = np.load(Path(folder) / "replay_deaths.npy", allow_pickle=False)


class SplitDuelingHead(nn.Module):
    """DuelingHead with one V and one row of A per goal. forward() is the sum over the goals."""

    def __init__(self, base, n_goals: int) -> None:
        super().__init__()
        hidden, self.n_goals = base.value[2].in_features, n_goals
        self.n_actions = base.advantage[2].out_features
        self.value = nn.Sequential(base.value[0], nn.ReLU(), nn.Linear(hidden, n_goals))
        self.advantage = nn.Sequential(base.advantage[0], nn.ReLU(), nn.Linear(hidden, n_goals * self.n_actions))

    def parts(self, x: torch.Tensor) -> torch.Tensor:
        a = self.advantage(x).view(-1, self.n_goals, self.n_actions)
        return self.value(x).unsqueeze(2) + a - a.mean(dim=2, keepdim=True)     # (B, K, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.parts(x).sum(dim=1)

    def merged(self, prefix: str) -> dict:
        """The ordinary dueling head that computes forward(): the last layers are summed over the goals."""
        out = {}
        for name, seq, rows in (("value", self.value, 1), ("advantage", self.advantage, self.n_actions)):
            out[f"{prefix}{name}.0.weight"], out[f"{prefix}{name}.0.bias"] = seq[0].weight, seq[0].bias
            out[f"{prefix}{name}.2.weight"] = seq[2].weight.view(self.n_goals, rows, -1).sum(0)
            out[f"{prefix}{name}.2.bias"] = seq[2].bias.view(self.n_goals, rows).sum(0)
        return {k: v.detach().clone() for k, v in out.items()}


class GoalAgent(DDQNAgent):
    def __init__(self, state_dim, n_actions, config, device, seed: int = 0) -> None:
        super().__init__(state_dim, n_actions, config, device, seed)      # the same start weights as the baseline
        if config.goals not in MODES[1:]:
            raise ValueError(f"goals must be one of {MODES[1:]}, got {config.goals!r}")
        if not (config.dueling and config.n_step > 1 and self.net.is_grid):
            raise ValueError("--goals needs --obs-type grid --dueling --n-step N > 1 (the only agent it was built for)")
        self.memory = GoalReplay(config.buffer_size, self.state_dim, self.rng)
        self.helper, self.threshold = None, None
        adam = {"fused": True} if (config.fused_adam and device.type == "cuda") else {}
        if config.goals == "split":
            self.gammas = [float(g) for g in config.goal_gammas.split(",")]
            if len(self.gammas) != len(GOALS):
                raise ValueError(f"--goal-gammas needs {len(GOALS)} numbers, for {GOALS}")
            for net in (self.net.online, self.net.target):
                net[-1] = SplitDuelingHead(net[-1], len(GOALS)).to(device)
            self.net.sync_target()
            for p in self.net.target.parameters():
                p.requires_grad = False
            self.optimizer = torch.optim.Adam(self.net.online.parameters(), lr=config.lr, **adam)
        else:
            flat = self.net.online[-1].value[0].in_features
            self.helper = nn.Sequential(nn.Linear(flat, 512), nn.ReLU(), nn.Linear(512, self.n_actions)).to(device)
            self.helper_opt = torch.optim.Adam(self.helper.parameters(), lr=config.lr, **adam)
            g = np.random.default_rng(20261218)      # the control's question: fixed, the same in every run
            self.projection = g.standard_normal((4, *self.state_dim[1:]))

    # --- learning ------------------------------------------------------------------------------------
    def cache_parts(self, parts: np.ndarray, death: bool) -> None:
        self.memory.add_parts(parts, death)

    def update_q_online(self, td_est: torch.Tensor, td_tgt: torch.Tensor) -> torch.Tensor:
        if self.cfg.goals == "split":
            return self._update_split()
        return self._update_helper(td_est, td_tgt)

    def td_estimate(self, state, action):
        self._batch = [state, action]
        if self.helper is None:
            q = self.net.online[-1].parts(self.net.online[:-1](state))
            self._est = q.gather(2, action.view(-1, 1, 1).expand(-1, len(GOALS), 1)).squeeze(2)      # (B, K)
            return self._est.sum(dim=1)
        body, head = self.net.online[:-1], self.net.online[-1]      # the same numbers as net(state), the features are kept
        self._features = body(state)
        return head(self._features).gather(1, action.view(-1, 1)).squeeze(1)

    def td_target(self, reward, next_state, done, discount=None):
        self._batch += [next_state, done]
        if self.helper is None:
            return None      # each goal has its own target: _update_split
        return super().td_target(reward, next_state, done, discount)

    def split_target(self, next_state, done, ret, disc) -> torch.Tensor:
        """(B, K): r_k + (1 - done) * gamma_k^m * Q_k,target(s', a*), a* = the best SUM of the online net."""
        with torch.no_grad():
            best = self.net(next_state, model="online").argmax(dim=1)
            q = self.net.target[-1].parts(self.net.target[:-1](next_state))
            q = q.gather(2, best.view(-1, 1, 1).expand(-1, len(GOALS), 1)).squeeze(2)
            return ret + (1.0 - done.float()).unsqueeze(1) * disc * q

    def _update_split(self) -> torch.Tensor:
        _, _, next_state, done = self._batch
        ret, disc = self.memory.goal_returns(self.memory.last_t0, self.cfg.n_step, self.gammas)
        to = lambda a: torch.from_numpy(a.astype(np.float32)).to(self.device)  # noqa: E731
        target = self.split_target(next_state, done, to(ret), to(disc))
        loss = sum(self.loss_fn(self._est[:, k], target[:, k]) for k in range(len(GOALS)))
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return loss.detach()

    def _labels(self) -> tuple[np.ndarray, np.ndarray]:
        t0, k = self.memory.last_t0, self.cfg.danger_k
        if self.cfg.goals == "danger":
            return self.memory.dead_within(t0, k)
        if self.threshold is None:      # once, from the burn-in's memory: as many "yes" as danger has
            every = np.arange(self.memory.n_added - self.memory.size, self.memory.n_added)
            dead, known = self.memory.dead_within(every, k)
            self.threshold = float(np.quantile(self._project(every[::7]), 1.0 - dead[known].mean()))
        return self._project(t0) > self.threshold, np.ones(len(t0), bool)

    def _project(self, t0) -> np.ndarray:
        m = self.memory.map_after(t0, self.cfg.danger_k)
        return sum(((m == c) * self.projection[c]).sum(axis=(1, 2)) for c in range(4))

    def _update_helper(self, td_est, td_tgt) -> torch.Tensor:
        loss = self.loss_fn(td_est, td_tgt)
        yes, known = self._labels()
        _, action, _, _ = self._batch
        logit = self.helper(self._features).gather(1, action.view(-1, 1)).squeeze(1)
        to = lambda a: torch.from_numpy(a.astype(np.float32)).to(self.device)  # noqa: E731
        each = nn.functional.binary_cross_entropy_with_logits(logit, to(yes), reduction="none")
        aux = (each * to(known)).mean()
        self.optimizer.zero_grad(set_to_none=True)
        self.helper_opt.zero_grad(set_to_none=True)
        (loss + self.cfg.helper_weight * aux).backward()
        self.optimizer.step()
        self.helper_opt.step()
        return loss.detach()      # the logged loss stays the DDQN loss

    # --- saving ---------------------------------------------------------------------------------------
    def checkpoint(self) -> dict:
        c = super().checkpoint()
        if self.cfg.goals == "split":
            model = {}
            for name, net in (("online", self.net.online), ("target", self.net.target)):
                model.update({f"{name}.{k}": v for k, v in net.state_dict().items() if not k.startswith(f"{len(net) - 1}.")})
                model.update(net[-1].merged(f"{name}.{len(net) - 1}."))
            c["goals"] = {"names": list(GOALS), "gammas": self.gammas, "model": c["model"]}
            c["model"] = model
        else:
            c["goals"] = {"helper": self.helper.state_dict(), "danger_k": self.cfg.danger_k, "threshold": self.threshold}
        return c

    def state_dict(self) -> dict:
        s = super().state_dict()
        if self.helper is not None:
            s["helper"] = {"net": self.helper.state_dict(), "opt": self.helper_opt.state_dict(), "threshold": self.threshold}
        return s

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        if self.helper is not None:
            self.helper.load_state_dict(state["helper"]["net"])
            self.helper_opt.load_state_dict(state["helper"]["opt"])
            self.threshold = state["helper"]["threshold"]
