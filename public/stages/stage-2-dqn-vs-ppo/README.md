# Stage 2 — DQN vs PPO: the protocol

Status: **protocol agreed** (Baruh + Alon, 2026-11-22). All nine decisions are decided; see
[Decisions for the team](#decisions-for-the-team) for the choice and the evidence. The sections
below were written as the 2026-11-20 proposal; where a decision changed it (PPO reward scale 1/15,
decision 9) the decision table wins. **Main runs done** on Alon's node (3 seeds × 2 algorithms, 1M
steps): [`reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md`](../../reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md).
Earlier GTX 1080 runs (replication, PPO at scale 1.0):
[`main-gtx1080-prelim-2026-11-21.md`](../../reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md).

Goal (from [the stage roadmap](../README.md#stage-2--dqn-vs-ppo)): a fair comparison of Double DQN
and PPO under the same step budget on 1-1. Background and metrics:
[project-background.md](../../docs/agent-instructions/project-background.md). Stage-1 findings this
builds on: [baselines-and-pilot.md](../../reports/stage-1-baseline/baselines-and-pilot.md).

## 1. What is held equal (the fairness rules)
| | Setting | Why |
|---|---|---|
| Budget unit | **agent steps** = env steps after frame skip 4 (1 agent step = 4 NES frames). For PPO, SB3's `total_timesteps` already counts steps summed over all envs, so the unit is the same | The env is the expensive part and the only thing both algorithms consume |
| Main budget | **1M agent steps** per run (= 4M frames). **Fallback: 500k** if node time is short (decided once for all runs, never per algorithm) | 1M is the upper end of the stage's 0.5–1M range; stage 1 showed 100k is far too little |
| Seeds | **3 training seeds per algorithm: 0, 1, 2** | Stage 1: seed-to-seed spread is large (random-floor seed means 558–794) |
| Level | **1-1** (`SuperMarioBros-1-1-v0`, gym-super-mario-bros 9.1.0, default reward) | 1-2 is reserved for stage 4 and is never used for tuning |
| Env, observations | `baseline_ddqn.env.make_env` for both: grayscale, 84×84 torch resize, stack 4, uint8 `(4, 84, 84)`; the network divides by 255. PPO builds its 8 envs with the same function (no `VecFrameStack`, the stack is already inside) | One code path, no drift between algorithms |
| Actions | **2-action set `[[right], [right, A]]`** (the tutorial's) | Stage-1 baseline. `SIMPLE_MOVEMENT` (7 actions) is an optional later variant, see decisions |
| Episode end | first death, flag, or the game timer (single-stage env: one life per episode). No step cap in training | Same as stage 1 |
| Network | the tutorial CNN for both: conv 8×8/4 (32) → conv 4×4/2 (64) → conv 3×3/1 (64) → 3136 → 512 → heads. DDQN: `baseline_ddqn.net`. PPO: a custom SB3 features extractor built from `baseline_ddqn.net.build_cnn` (all layers up to the 512 ReLU), heads by SB3 (policy 512→2, value 512→1, shared extractor). This is the same shape as SB3's `NatureCNN`. Optional fast layers (`BlockConv`) on AMD for both | Capacity is not a confound |
| Precision, optimizer | FP32, Adam (fused Adam allowed on the node, it is the same algorithm) | Stage-0/1 measurements: AMP is slower on Pascal and with the fast layers |
| Evaluation | identical for both, section 3 | |

What is deliberately **not** equal: each algorithm keeps its own standard hyperparameters
(section 2) and its own initialisation (SB3 uses orthogonal init, the DDQN port PyTorch's
default). We compare "DDQN as commonly configured" with "PPO as commonly configured", not two
tuned-to-death agents. Stage 3 does the limited tuning.

## 2. Algorithm settings
### Double DQN (the stage-1 port, `public/project/src/baseline_ddqn/`)
| Setting | Value | Source |
|---|---|---|
| Learning rate, optimizer, loss | 2.5e-4, Adam, SmoothL1 | tutorial |
| Batch, learn every, target sync | 32, every 3 agent steps, every 10k steps | tutorial |
| Replay buffer | 100k transitions, uint8 frames (≈ 5.6 GB peak host RAM, stage 1) | tutorial |
| Burn-in | 10k steps (no updates) | tutorial |
| Gamma | **0.9** (tutorial) for the main comparison; **0.99 flagged as a tuning candidate** | tutorial; see decisions |
| Exploration | **PROPOSAL: linear epsilon 1.0 → 0.05 over the first 10% of the budget** (100k steps at 1M, 50k at 500k), then 0.05 | SB3/DQN practice (`exploration_fraction` 0.1, final 0.05). The tutorial's multiplicative 0.99999975 is still at 0.78 after 1M steps (stage-1 table), so a 1M run would mostly measure random play |
| Checkpoints | at every evaluation point (section 3) and at the end, under `--out` | |

Code (in `train.py` since 2026-11-20; defaults unchanged, so stage-1 commands replay bit for bit,
checked on a short CPU run): `--eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05`,
periodic evaluation `--eval-every 50000 --eval-episodes 10 [--eval-seed 1000 --save-at-eval]`
with `mario_common.evaluate` (eval.csv + `summary.json["eval"]`; evaluation does not change the
training trajectory, also checked), node entry file `public/project/scripts/train_baseline_ddqn.py`.
30k-step check on the GTX 1080: 88.8 training steps/s, eval about 106 steps/s.
Job drafts for the 6 main runs: `baruh/jobs-drafts/stage-2/` (not submitted).

### PPO (Stable-Baselines3 2.9.2, Atari-style defaults from rl-zoo)
| Setting | Value |
|---|---|
| Parallel envs | `n_envs` 8 (`SubprocVecEnv`, `if __name__ == "__main__":` on Windows), env seeds `seed*100 + i` |
| Rollout | `n_steps` 128 per env → 1,024 steps per update (≈ 977 updates in 1M) |
| Minibatch, epochs | `batch_size` 256 (4 minibatches), `n_epochs` 4 |
| Learning rate | 2.5e-4, **linear decay to 0** over the budget |
| Clip range | 0.1 (constant; rl-zoo also decays it linearly — we keep it constant, one less knob) |
| `ent_coef`, `vf_coef`, `max_grad_norm` | 0.01, 0.5, 0.5 (SB3 default) |
| `gamma`, `gae_lambda` | 0.99, 0.95 |
| Policy | `CnnPolicy` with the tutorial-CNN features extractor (section 1), `normalize_images=True` (÷255) |
| Training-time episode stats | SB3 `VecMonitor` (return, length) + our own `max_x` / `flag_get` / `end_reason` from `info` |

Code: `public/project/src/ppo_sb3/` (`python -m ppo_sb3.selftest`), node entry file
`public/project/scripts/train_ppo.py`. Every value above is a flag; `--reward-scale` (default 1.0)
is an opt-in variant, see decision 9.

100k pilot on the GTX 1080 (`ppo_basic_1-1_s0_pilot100k`, 8 envs, seed 0): 734.9 training
steps/s (606.8 overall, 165 s wall), 509 training episodes, best training max_x 1784, no flag.
Eval (deterministic policy + eps 0.05 + mixed starts): mean max_x 625.2 at 50k and 545.7 at 100k,
pooled 585.5; no completion. Two findings for the team:
- **Policy collapse at the default reward scale:** value loss in the thousands, and at 7,168 steps
  approx_kl 0.52 with clip fraction 0.75, after which the entropy fell from ≈ 0.68 to 0.03–0.07 within two updates
  (max ln 2 ≈ 0.69). A side pilot with `--reward-scale 1/15` did not collapse (746.8 steps/s,
  best training max_x 2473) but its deterministic eval was no better (pooled 544.5).
- **Deterministic eval under-rates PPO early:** re-evaluating the basic pilot's final checkpoint
  with sampled actions instead of `deterministic=True` (same eval seed) gave mean max_x ≈ 1104
  vs 545.7 (a scratch check, not in `train.py`). See decision 8.

RAM measured in the pilot (Windows, CUDA torch): ≈ 5.7 GB working set per run (main process
≈ 1.5 GB + 8 workers × ≈ 0.52 GB), but ≈ 15.4 GB **committed** memory (each worker maps the CUDA
torch DLLs, ≈ 1.7 GB commit). Three runs side by side would need ≈ 46 GB of commit on a 32 GB PC,
so the pagefile matters; Alon's 0.3 GB per worker should be re-measured on the node's ROCm venv.

## 3. Evaluation (both algorithms, identical)
The emulator is deterministic, so a deterministic policy (greedy DQN, or PPO with
`deterministic=True`) replays one identical episode: 10 greedy episodes are 1 sample. The library
`mario_common.evaluate` therefore perturbs every evaluation episode, seeded per episode:
- **random start**: 0–30 agent steps (uniform) before the policy takes over. Default
  `start_mode="mixed"`: each prefix step is NOOP, right, or right+A. Measured (see the
  `evaluate.py` docstring): a prefix from the 2-action set alone does almost nothing — both actions
  move right at the same speed and SMB enemies are triggered by scroll position, so always-right
  reached the first Goomba in the same state 10 of 10 times; NOOP-only only delays the same
  encounter. "mixed" changes Mario's sub-position and speed a little.
- **epsilon-greedy, eps 0.05**: after the start, each step is uniformly random with probability
  0.05 (the Mnih et al. 2015 evaluation setting). For a learned policy this is the main source of
  diversity.

| Setting | Value |
|---|---|
| When | every **50k agent steps** (20 points in 1M, 10 in 500k) and at the end; DDQN also once after burn-in |
| Episodes per point | **10** on 1-1, cap 2,000 agent steps per episode |
| Policy | DDQN: argmax Q (online net). PPO: `model.predict(obs, deterministic=True)`. The evaluator adds eps and the start |
| Eval seed | **PROPOSAL: fixed `seed=1000` for every point, run and algorithm**, so episode *i* gets the same perturbation everywhere (paired comparison). Never equal to a training seed |
| Budget | evaluation steps do **not** count toward the 1M training steps; they cost wall time |
| Output | `<out>/eval.csv`: `train_step` + `mario_common.EVAL_COLUMNS` per episode; aggregates go into `summary.json` under `"eval"` |
| Final number | **PROPOSAL: the mean over the last 3 evaluation points (30 episodes)**, not the best point — choosing the best point would be tuning on the evaluation |

Always report `distinct_episodes` next to each aggregate (how many different episodes the 10
really are).

## 4. Metrics (reported per run, then over the 3 seeds)
| Metric | Definition |
|---|---|
| Completion rate | share of evaluation episodes with `flag_get` |
| Max x-progress | per-episode `max_x`: mean, median, max; and the share past x = 296 / 1000 / 2000 (the tail moves first, stage 1) |
| Mean return | default 9.1.0 reward, secondary only ("reward alone is not success") |
| Mean length | agent steps per evaluation episode |
| Sample efficiency | (a) agent steps until the evaluation mean `max_x` first reaches **1000**; (b) agent steps until the **first flag** — in an evaluation episode, and separately in a training episode. "Not reached" is reported as > budget (censored), never dropped |
| Variance across seeds | the 3 seed values of each final metric, their mean and sample std (n−1); learning curves as the seed mean with the min–max band. With 3 seeds we report all three, not only a p-value. Bootstrap CIs with numpy only (no scipy on the venvs) |
| Reference lines | random floor (pooled 90 episodes: mean max_x 661.7, return 572.8) and Always-Right (296) from stage 1, re-measured once with the stage-2 evaluator for the same perturbation |
| Throughput | agent steps/s, wall time, peak RAM, device — in `summary.json` |

## 5. Fixed vs tuned
| Fixed in stage 2 (both algorithms) | Tuned — only in stage 3, only for the better algorithm |
|---|---|
| level 1-1, default reward, 2 actions, frame skip 4, 84×84×4 obs, tutorial CNN | learning rate, batch size (project-background: "limited tuning") |
| budget 1M (or 500k for all), seeds 0–2, evaluation protocol | DDQN gamma 0.99 (one variant), if the team wants it in stage 3 |
| DDQN tutorial hyperparameters + the agreed epsilon schedule | reward shaping variants (stage 3) |
| PPO Atari-style settings above | SIMPLE_MOVEMENT action set (optional, later) |

No hyperparameter is changed between seeds or after looking at stage-2 results; any change after
the runs start means rerunning all seeds of that algorithm.

## 6. Compute plan (6 runs × 1M on Alon's node)
Estimates only, from Alon's and Baruh's measurements (`public/docs/agent-instructions/compute.md`,
stage-1 report). A short pilot on the node replaces them before the full plan is sent.

| | Measured basis | 1M steps, one run | 3 seeds |
|---|---|---|---|
| PPO | node, 16 envs: ≈ 1,140 steps/s alone, ≈ 727 each with 3 at once | ≈ 15 min alone; ≈ 23 min with 3 side by side. **We use 8 envs**, which steps fewer emulators in parallel: assume up to ≈ 2× slower, i.e. ≤ 45 min | one round of 3 side by side: ≈ 25–45 min + evaluation |
| DDQN | GTX 1080: 80.8 steps/s overall (130 without updates) → 1M ≈ 3.5 h | node: updates are ≈ 1.5× faster with fast layers + fused Adam (840–930 vs 558 upd/s), but acting/emulator/preprocessing dominate (130 steps/s even without updates). Estimate ≈ 100–150 steps/s → **≈ 2–3 h** | DQN jobs run one at a time on the node until Alon has measured them: ≈ 6–9 h of awake time; side by side (RAM 3 × 5.6 GB fits in 32 GB) if Alon allows |
| Evaluation | single env + one forward pass per step, ≈ 105 steps/s measured on the GTX 1080 (both algorithms); 10 episodes ≈ 1.5k–3k steps early, up to 20k when the agent survives long | ≈ 10–30 s per point early, up to ≈ 2–3 min late; 20 points ≈ 5–40 min per run | matters most for PPO, where it can be as long as training |

- **Total ≈ 7–11 h of node awake time for the 6 runs** (PPO ≈ 1 h, DDQN the rest).
  Fallback 500k: about half.
- Job limits: `budget` ≤ 6 h per job and a job cannot resume from an earlier run's files, so each
  run must finish (train + evaluate) inside one job. DDQN at 1M needs ≥ ≈ 55 steps/s including
  evaluation to fit; a node shut-down restarts the run from the beginning.
- One job file per run (`<algo>_default_1-1_s<seed>`, e.g. `ppo_default_1-1_s0`), command
  `python <script>.py --out {out} --seed <s> ...`. Heavy outputs (checkpoints) stay on the node;
  `metrics.csv`, `eval.csv`, `summary.json` come back through the result.
- Pilots and debugging first on the GTX 1080 (≤ 100k steps), as in `compute.md`'s routing table.
  The GTX 1080 can also run a DDQN seed itself (≈ 3.5 h) if the node queue is long.
- Local runs (GTX 1080) can be queued and made resumable: the same job files go into the local
  queue (`public/project/scripts/run_queue.py`, set `status: open`, `gpu: cuda`), which adds
  `--snapshot-every` and relaunches a crashed or rebooted run with `--resume` (bit-identical on
  CPU or with `--deterministic`; on CUDA without it, as close as any rerun). The node job rule
  above is unchanged. Guide: [stage-0 RUNNING.md](../stage-0-environment/RUNNING.md).

## 7. Exit criteria
1. The team has decided every item in [Decisions for the team](#decisions-for-the-team).
2. Code in `public/project/src/` (reviewed PR): DDQN with the agreed schedule and periodic
   evaluation; PPO with the shared env and CNN; both use `mario_common` and the listener rules
   (one `python <file.py>` call, write only under `--out`, `metrics.csv` + `summary.json`, STOP file).
3. A ≤ 100k-step pilot of each algorithm finishes on the GTX 1080, with eval points, and its
   throughput is used to re-check the compute plan.
4. **3 seeds × 2 algorithms at the agreed budget** (1M, or 500k for all) finished; one experiment
   record per run in `public/experiments/stage-2-dqn-vs-ppo/`.
5. `public/reports/stage-2-dqn-vs-ppo/`: learning curves (seed mean + band, x = agent steps) for
   mean max_x, completion rate and return; the metrics table of section 4; the floor lines; the
   limitations (one level, default reward, 2 actions, deterministic emulator).

## Decisions for the team
**All decided on 2026-11-22 (Baruh + Alon)**, on Alon's node tests: every alternative with 3 seeds ×
1M steps, one change at a time. Score = mean max_x over the last 3 eval points (30 episodes),
mean over seeds 0–2. Data and recomputation:
[`experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/`](../../experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/README.md);
alternatives table: [main-node report, section 2](../../reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md).

| # | Decision | Decided (2026-11-22) | Evidence (one line) |
|---|---|---|---|
| 1 | DDQN epsilon schedule | **Linear 1.0 → 0.05 over the first 100k steps** (10% of 1M), then 0.05 | 1175.9 vs 982.4 (0.1 at 200k), 771.6 (0.1 at 100k), 657.7 (tutorial); every agreed seed above every alternative seed |
| 2 | DDQN gamma | **0.9**; the report states the horizon difference (≈ 10 vs ≈ 100 agent steps for PPO's 0.99) | γ 0.99 scored 753.4 vs 1175.9, lower for all 3 seeds |
| 3 | Action set | **2 actions `[[right], [right, A]]`** for the main comparison; `SIMPLE_MOVEMENT` (7) DDQN reported as an **extra result** | 7 actions: 1532.9 ± 115.0, the biggest effect found, the only eval completions (2 of 90) |
| 4 | Budget | **1M** agent steps | every node run fit (wall time per run: DDQN 6,757–9,810 s, PPO 1,070–2,384 s) |
| 5 | Evaluation protocol | **ε 0.05 + mixed random starts 0–30, 10 episodes every 50k, eval seed 1000, final = mean of the last 3 points**; sticky actions as an optional robustness line | `start_mode=actions` lowers episode variety (DDQN 1246.5 / PPO 619.9); sticky p 0.25: DDQN 1043.6 / PPO 1.0 610.5 |
| 6 | PPO details | **8 envs, constant clip 0.1, lr linear decay, tutorial CNN** | 16 envs 656.2, NatureCNN 680.9 vs 637.5 (scale 1.0): within noise, neither prevents the collapse |
| 7 | DDQN runs side by side on the node | **3 at once with Alon's compact replay buffer** (Alon's call) | byte-identical batches; ≤ 2.3 GB RAM per run (Alon) |
| 8 | PPO evaluation mode | **top action (`deterministic=True`) + ε 0.05 is the score**; sampled actions reported as a second line | 1/15: top 793.2 vs sampled 758.4 (−34.8, CI [−262.1, +161.5]) |
| 9 | PPO reward scale | **1/15** (`--reward-scale 0.0666667`); the three `alt9_ppo_rs15` node runs are the PPO main runs; scale 1.0 is an ablation | scale 1.0 collapsed 3/3 seeds (largest approx_kl 0.49–1.08, s1 never recovered), 1/15 none (≤ 0.037); 793.2 vs 637.5 |

Fairness of decision 9 (to state in the report): the score is max_x, which the scale does not
touch; the scale bounds PPO's value loss the way SmoothL1 bounds DDQN's TD errors.

## Shared code for stage-2 scripts
`public/project/src/mario_common/` (check: `python -m mario_common.selfcheck` from
`public/project/src`, or `python public/project/src/mario_common/selfcheck.py` from the repo root):
- `run_io`: `resolve_out`, `should_stop`, `MetricsWriter`, `write_summary` (atomic), `git_commit`
  (no git process), `versions`, `set_seeds`, `utc_now`.
- `evaluate`: `evaluate(policy_fn, make_env_fn=None, episodes=10, seed=0, eps=0.05,
  random_start_max=30, start_mode="mixed", ...)` → per-episode rows + aggregate; `aggregate(rows)`;
  `EVAL_COLUMNS`.
