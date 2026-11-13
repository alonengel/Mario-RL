# public/project — shared code

No training code yet: only `scripts/smoke_test.py` and the pinned `requirements-*.txt` files.
Stable code is promoted here from the member folders via PR.

Planned layout (from the team's work plan, subject to change):
```
project/
├── configs/          # YAML per experiment (algo, reward, level, seed, steps)
├── src/
│   ├── environment.py   # make_env(): gym-super-mario-bros 9.x + wrappers
│   ├── wrappers.py      # SkipFrame, GrayScale, Resize, FrameStack
│   ├── rewards.py       # basic vs shaped reward
│   ├── baselines.py     # Random, Always-Right
│   ├── train_dqn.py / train_ppo.py
│   └── evaluate.py      # completion rate, max x-progress, return, sample efficiency
├── scripts/          # smoke_test.py, run helpers
├── requirements-rocm.txt   # Alon's 7900 XTX
├── requirements-cu126.txt  # GTX 1080 machines
└── requirements-common.txt # shared pins (env, logging)
```
Week-1 task: the **install feasibility check** on every machine (see `docs/agent-instructions/compute.md`).
