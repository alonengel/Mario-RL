"""B3: act on a PPO policy and a DDQN together, no training.

    preference(a) = log pi_PPO(a|s) + beta * (Q(s,a) - mean_a Q(s,a)) / scale,   action = argmax

scale = that DDQN's mean absolute action gap |Q(s,a0) - Q(s,a1)| over the states where it chooses
the action in its own seed-2000 evaluation on 1-1. With 2 actions, (Q - mean) / scale is therefore +-0.5
on average: at beta 1 a typical Q gap weighs as much as a PPO log-odds of 1.
beta = 0 is the PPO parent's top action, beta = inf the pure DDQN.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from generalization.loaders import load_ddqn, load_ppo


def preference(logp: np.ndarray, q: np.ndarray, beta: float, scale: float) -> np.ndarray:
    if math.isinf(beta):
        return q
    return logp + beta * (q - q.mean()) / scale if beta else logp


class HybridPolicy:
    """policy_fn for mario_common.evaluate. Use with on_episode_start=policy.on_episode_start."""

    def __init__(self, ppo_path, ddqn_path, beta: float, scale: float = 1.0) -> None:
        if not (beta >= 0 and scale > 0):
            raise ValueError(f"need beta >= 0 and scale > 0, got {beta}, {scale}")
        ppo, ddqn = load_ppo(ppo_path, "cpu"), load_ddqn(ddqn_path, "cpu")
        if ppo.obs_type != ddqn.obs_type:
            raise ValueError(f"the parents see different inputs: {ppo.obs_type} and {ddqn.obs_type}")
        self.policy, self.net, self.obs_type = ppo.model.policy, ddqn.net, ppo.obs_type
        self.beta, self.scale = float(beta), float(scale)
        self.stats: list[dict] = []  # one entry per episode, over the steps where the policy chose

    def on_episode_start(self) -> None:
        self.stats.append({"decisions": 0, "parents_disagree": 0, "differs_from_ppo": 0,
                           "differs_from_ddqn": 0, "abs_gap_sum": 0.0})

    @torch.no_grad()
    def parents(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(log pi(.|s), Q(s,.)) as float64."""
        t, _ = self.policy.obs_to_tensor(np.asarray(obs))
        logp = self.policy.get_distribution(t).distribution.logits[0]  # normalized log-probabilities
        s = torch.from_numpy(np.asarray(obs, dtype=np.uint8)).unsqueeze(0)
        return logp.double().numpy(), self.net(s, model="online")[0].double().numpy()

    def __call__(self, obs: np.ndarray) -> int:
        logp, q = self.parents(obs)
        a, ppo, ddqn = int(preference(logp, q, self.beta, self.scale).argmax()), int(logp.argmax()), int(q.argmax())
        st = self.stats[-1]
        st["decisions"] += 1
        st["parents_disagree"] += ppo != ddqn
        st["differs_from_ppo"] += a != ppo
        st["differs_from_ddqn"] += a != ddqn
        top = np.sort(q)
        st["abs_gap_sum"] += float(top[-1] - top[-2])
        return a
