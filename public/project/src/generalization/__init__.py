"""Stage 4: zero-shot generalization of 1-1-trained agents to other levels (1-2 first).

    loaders          load a DDQN .pt / SB3 PPO .zip checkpoint as a policy for mario_common.evaluate
                     (auto-detect by extension; PPO deterministic or seeded sampling), plus the
                     non-learning reference policies
    evaluate_levels  CLI: every checkpoint x PPO mode x level with the stage-2 protocol ->
                     eval_levels.csv + summary.json (gap and ratio vs the base level), STOP-aware

Node entry file (no -m): python public/project/scripts/eval_generalization.py --out {out} ...
Check: python public/project/src/generalization/selfcheck.py   (about a minute on CPU, no GPU needed)

Imports baseline_ddqn, ppo_sb3 and mario_common read-only; nothing in those packages is changed.
"""
from .loaders import (LoadedPolicy, detect_algo, load_checkpoint, load_ddqn, load_ppo, make_reference,
                      resolve_checkpoint)

__all__ = ["LoadedPolicy", "detect_algo", "load_checkpoint", "load_ddqn", "load_ppo", "make_reference",
           "resolve_checkpoint"]
