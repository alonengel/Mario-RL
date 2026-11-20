"""Stage-3 reward shaping: the env default reward vs our shaped reward, behind one wrapper.

The reward is a property of the env, not of the algorithm, so both stage-2 algorithms (Double
DQN and PPO) can train on either variant without code changes: build the env with
`rewards.make_shaped_env(variant=...)`, or put `rewards.ShapedReward` into any wrapper stack
directly after `JoypadSpace` (see the rewards module docstring for why it goes there).

Modules:
    rewards     ShapingConfig (all coefficients), ShapedReward (the wrapper),
                make_shaped_env() (baseline_ddqn's stack with the shaping inserted)
    selfcheck   python -m shaping.selfcheck: scripted, deterministic rollouts that show every
                term firing (seconds, no GPU, no training)

The stage protocol is in public/stages/stage-3-reward-shaping/README.md.
"""

__all__ = ["rewards", "selfcheck"]
