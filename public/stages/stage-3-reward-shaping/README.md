# Stage 3 — Reward shaping

> **Status (2026-11-23): main comparison done, PRELIMINARY.** Double DQN (the stage-2 winner,
> decision 1), shaped vs default reward, 3 + 3 seeds × 1M steps on the GTX 1080: shaped 832.8 ± 224.3
> vs default 1,018.2 ± 115.2 (paired CI of the difference [−566.0, +86.3]), within run-to-run noise;
> no reward hacking flagged; no better transfer to 1-2.
> [Record](../../experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/README.md),
> [report](../../reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md). Decisions 1–4 decided
> by Baruh 2026-11-23 ([table](#decisions-for-the-team)): stage 3 on both algorithms; PPO `shaped`
> at reward scale 1/15, 3 seeds, queued on Alon's node. Videos of the GTX checkpoints:
> [VIDEOS.md](VIDEOS.md) (node checkpoints not recorded yet). Still open: decisions 5–8 (tuning
> grid, re-tuned hacking thresholds, ablations). The "PPO is the provisional candidate" lines below
> predate stage-2 decision 1 and stage-3 decision 1.
>
> Earlier status: piloted on branch (Baruh's agent, 2026-11-20, branch `baruh/stages-0-1`).
> 100k-step PPO pilot, default vs shaped, 3 seeds each:
> [record](../../experiments/stage-3-reward-shaping/2026-11-20_ppo-shaping-pilot-100k/README.md),
> [report](../../reports/stage-3-reward-shaping/pilot-2026-11-20.md). Its recommendations (stall
> term, reward scale) feed decisions 2 and 4 below.
> The reward code, the trainer flags, the logged columns, the hacking checks and the analysis
> script are ready and tested. Job drafts: `baruh/jobs-drafts/stage-3/` (not submitted).
> Everything marked **PROPOSAL** waits for the team; the list is in
> [Decisions for the team](#decisions-for-the-team). The algorithm is the better one from stage 2;
> until stage 2 is decided, **PPO is the provisional candidate** (see [Protocol](#protocol)).

## Goal
Compare the **env default reward** of gym-super-mario-bros 9.1.0 with **our shaped reward**
(dense progress, completion bonus, death and stall penalties, small time cost) using one
algorithm, the same budget and ≥ 3 seeds per variant. Watch for reward hacking. Then do limited
tuning (learning rate, batch size) of that algorithm, kept apart from the final evaluation.

Success is judged by **level completion and x-progress, never by the training reward**. The two
variants pay different amounts, so their returns cannot be compared with each other.

## The two variants

### `default`: the 9.1.0 reward, unchanged
Read from the installed `gym_super_mario_bros/smb_env.py` (`_get_reward`, per emulator frame):

| Term | Per frame | Notes |
|---|---|---|
| progress | `x − x_max` at a new best x, else 0 | a jump > 5 px in one frame (pipe / area change) pays 0; going back costs nothing |
| time | `clock_now − clock_last` | −1 per in-game clock tick, measured about every 20 frames on 1-1 (≈ −0.05 per frame) |
| score | score gain / 100 | gains only |
| coins | 5 per coin | |
| powerup | 5 × change of `min(status, 2)` | negative when Mario shrinks |
| completion | +50 once, at `flag_get` | |
| death | −25 on every dying/dead frame | single-stage envs end on the first such frame, so it fires once |
| **clip** | **sum clipped to [−15, +15] per frame** | in `nes_py`'s `step()`, via `reward_range = (−15, 15)` |

`info["reward_components"]` has the unclipped terms of the frame, `reward_total_unclipped` /
`reward_total_clipped` their sums. **The clip matters:** the death penalty becomes at most −15
(Always-Right's death frame: −25 + 2 progress = −23 → −15) and the completion bonus at most +15,
next to about 3,100 progress points for a whole level. So the default reward hardly tells the agent
that dying or finishing matter, beyond losing or gaining future progress.

Other info keys (verified by a rollout): `x_pos`, `x_pos_max`, `y_pos`, `time` (400 at the start),
`coins`, `score`, `life`, `lives`, `status` (`small`/`tall`/`fireball`), `powerup_level`,
`flag_get`, `is_dying`, `is_dead`, `world`, `stage`, `area`, `player_state`, plus normalized ones
(`progress`, `progress_max`, `clear`, `death`, `timeout`, ...).

### `shaped`: our proposal
Per emulator frame, coefficients in `shaping.rewards.ShapingConfig` (defaults below):

| Term | Per frame | Default | Per agent step (×4) | Why |
|---|---|---|---|---|
| progress | `progress_coef × clip(x − x_prev, ±dx_clip)` | 1.0, clip 5 px | up to about ±12 | dense and **signed**: walking back is paid back, so the sum is about (final x − start x) and cannot be farmed by going back and forth |
| completion | once, at `flag_get` | **+500** | | finishing must clearly beat dying near the flag |
| death | once, at the first dying frame | **−100** | | not clipped away, unlike the default −25 |
| stall | while no new best x for > `stall_frames` frames | −0.1 after 240 frames | −0.4 after 60 steps | stuck at a pipe or wall must cost |
| time | always | −0.01 | −0.04 | small push to move; 5× weaker than the default clock term, because the stall term already punishes standing still and a strong time cost pushes the agent into enemies |

No clip on the sum. Scenario numbers from `python -m shaping.selfcheck`:

| Scripted policy (1-1, seed 0) | Ends | Default return | Shaped return | Shaped terms |
|---|---|---|---|---|
| Always-Right | dies at x = 296, agent step 40 | 231.0 | 154.4 | progress +256, death −100, time −1.6, stall 0 |
| Jump on steps 26–30, then right | stuck at the first pipe (best x 435 at step 59), cut at 300 steps | 336.0 | 310.0 | progress +394, stall −72 (from step 120 on), time −12 |

### Where the wrapper sits, and how to use it
`ShapedReward` goes **directly after `JoypadSpace`, before `SkipFrame`**:
- it sees every frame, so the death/completion frame, the dx clip and the stall counter are exact;
- `SkipFrame` then sums the shaped per-frame reward over 4 frames, exactly as it sums the default
  one, so the variants differ **only** in the reward function;
- `SkipFrame` keeps only the last frame's info, so all diagnostics are **running episode sums**.

The constructor refuses a frame-skip wrapper below it. `variant="default"` is a pure passthrough:
the selfcheck shows it is step-for-step identical (observations and rewards) to
`baseline_ddqn.env.make_env`.

```python
from shaping.rewards import ShapingConfig, make_shaped_env
env = make_shaped_env("1-1", variant="shaped", config=ShapingConfig(death_penalty=-50), seed=0)
```

Info keys added on every step (episode sums since the reset): `reward_variant`,
`shaped_components` (default: the 7 env terms + `clip`; shaped: progress, completion, death,
stall, time; the terms add up to `shaped_return`), `shaped_return`, `env_return` (the default
reward, logged **for both variants**), `stall_frames`.

## How to run
Both trainers (`baseline_ddqn.train`, `ppo_sb3.train`) and their node entry files
(`public/project/scripts/train_baseline_ddqn.py`, `train_ppo.py`) take the same reward flags
(`shaping/cli.py`):

```
--reward {default,shaped}        # default: the 9.1.0 reward, stage-1/2 behaviour unchanged
--shaping-config PATH            # JSON or YAML with (some) ShapingConfig fields (only with --reward shaped)
--shaping KEY=VALUE              # repeatable override, applied after the file (only with --reward shaped)
--run-name NAME                  # default <algo>_basic_<level>_s<seed> / <algo>_shaped_<level>_s<seed>
```

Fields for `--shaping`: `progress_coef`, `dx_clip`, `completion_bonus`, `death_penalty`,
`stall_frames` (int), `stall_penalty`, `time_cost`. Unknown keys, wrong types, and `--shaping`
together with `--reward default` are errors, so a run can never carry a config that was ignored.

```
# from the repo root; the stage-2 PPO main-run command plus --reward shaped and a run name
python -u public/project/scripts/train_ppo.py --out <runs>/stage-3-reward-shaping/ppo_shaped_1-1_s0 \
    --run-name ppo_shaped_1-1_s0 --seed 0 --total-steps 1000000 --n-envs 8 \
    --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --reward shaped

# an ablation: one coefficient changed (exploratory, 1 seed)
python -u public/project/scripts/train_ppo.py --out ... --run-name ppo_shaped-d25_1-1_s0 \
    --seed 0 ... --reward shaped --shaping death_penalty=-25

# DDQN: the same flags on train_baseline_ddqn.py
```

Rules that keep the comparison clean:
- Every flag except `--reward` / `--shaping*` / `--run-name` must be **identical** to the stage-2
  main runs of the same algorithm (budget, eval protocol, `--fast-layers`, `--fused-adam`,
  `--reward-scale`, device type). `--fast-layers` changes the numerics, so node runs (with it) and
  GTX-1080 runs (without it) are not mixed inside one comparison.
- With `--reward default` the outputs are **bit-identical to the stage-2 code** on every old column
  (checked 2026-11-20: a 300-step DDQN run incl. losses / Q / eval, and a 1,024-step PPO run incl.
  `progress.csv`). That is what lets the stage-2 runs count as the `default` arm (Protocol, step 2).
- Training and evaluation envs are both built with `shaping.rewards.make_shaped_env`, so DDQN and
  PPO apply the shaping identically.

## What is logged
`metrics.csv` (one row per training episode, both trainers) and `eval.csv` (one row per evaluation
episode) keep their stage-2 columns and get `mario_common.episode_stats.EPISODE_STAT_COLUMNS`
appended:

| Column | Variant | Meaning |
|---|---|---|
| `return` | both | the reward the agent **trained on** (PPO: unscaled, even with `--reward-scale`). Not comparable across variants |
| `default_return` | **both** | the 9.1.0 default reward of the same episode: **the common scale**. Compare variants on this, never on `return` |
| `shaped_return`, `shaped_<term>` | shaped only | the shaped return and its terms (progress, completion, death, stall, time); the terms sum to `shaped_return` |
| `stall_frac` | both | share of agent steps without a new best x |
| `stall_tail` | both | agent steps since the last new best x when the episode ended |
| `jump_frac` | both | share of agent steps with right+A |
| `time_left`, `score_gain`, `coins_gain` | both | in-game clock at the end; score and coins gained in the episode |
| `hack_flags` | both | `;`-separated episode flags from `mario_common.hacking` (empty = none) |
| `max_x`, `flag_get`, `end_reason` | both | unchanged from stage 2: **the success metrics** |

- `summary.json`: `config.reward` (variant, the full `ShapingConfig`, the config file) and
  `hacking` (`mario_common.hacking.flag_run` over all training episodes).
- The evaluation aggregate (`mario_common.evaluate`, `summary.json` → `eval`) is scored by
  completion and `max_x`, and also reports `default_return_mean`, `shaped_return_mean`,
  `stall_frac_mean`, `jump_frac_mean` and `flagged_episodes`.
- Inside the env, `info["env_return"]` is the running default return and `info["shaped_return"]`
  the running shaped one; the CSV columns above are their end-of-episode values.

## Hacking checks
`mario_common/hacking.py` turns the indicators into flags. The thresholds (`HackingThresholds`)
are **heuristics chosen from known 1-1 numbers, not fitted**: a flag means "look at this episode
(curve, video)", not "this is hacking".

| Flag | Level | Fires when (default `HackingThresholds`) | Risk it targets |
|---|---|---|---|
| `stall` | episode | length ≥ 100 steps and `stall_frac` ≥ 0.7 | standing still / over-caution |
| `death_after_stall` | episode | died (no flag) with `stall_tail` ≥ 60 steps | suicide when stuck |
| `clock_out` | episode | no flag and `time_left` ≤ 10 clock ticks | hesitating until the timer ends |
| `jump_spam` | episode | length ≥ 100 steps and `jump_frac` ≥ 0.95 | holding right+A all the time |
| `score_farming` | episode | score/100 + 5 × coins ≥ 25 and > 0.3 × x-progress | brick / coin farming (default reward) |
| `unexplained_reward` | episode | return > what progress + completion (+ score/coins, default) explain, by > 50 | a reward bug or an exploit |
| `stall_high_return` | episode | `stall` and the return still ≥ the explained amount | being paid while stuck |
| `return_up_x_flat` | run | training return of the last 100 episodes > 20 % above the first 100, mean `max_x` changed < 5 % | "return goes up, success does not" |
| `shaped_up_default_down` | run | `shaped_return` up > 20 % while `default_return` went down (first vs last window) | the shaping pays for something the task does not want |
| `frequent_<flag>` | run | an episode flag in ≥ 25 % of the last 100 episodes | a habit, not a one-off |

Run flags need at least 20 episodes (the windows shrink to half the run when it is shorter than 200 episodes). x-progress uses a 1-1 start x of 40 (`X_START`). Re-judge any finished run (e.g. after re-tuning the
thresholds) with `python -m mario_common.hacking <run_dir>` from `public/project/src`.

Known caveat: random-ish early agents blocked at a pipe already reach `stall_frac` 0.4–0.7, so
`stall` can be noisy early in training. **PROPOSAL:** re-tune the thresholds once, after the first
3 shaped runs, on the training episodes only, then freeze them for the report.

## Reward-hacking risks to watch

| Risk | Variant | What it looks like | How to detect it |
|---|---|---|---|
| Score / coin farming | default | hitting the multi-coin brick or breaking bricks in place; stomping instead of moving | `score_farming`; `score_gain` / `coins_gain` grow while `max_x` is flat; long episodes; video |
| Standing still / hesitating | both | waiting before a Goomba or a pipe until the clock runs out | `stall`, `clock_out`; high `stall_frac`, long `stall_tail`, episode length near the clock limit (~2,000 steps) with low `max_x` |
| Jump spam | both (jumping is free) | holding or toggling right+A all the time; it can pass one obstacle and then miss timing elsewhere | `jump_spam`; `jump_frac` near 1.0; video |
| Suicide when stuck | shaped | if a stall would cost more than −100, dying is "cheaper" (stalling until the clock runs out, ~8,000 frames, costs about −780 in stall terms plus −80 in time cost) | `death_after_stall`; death x clustered at one spot after a stall. Mostly limited by our action set: Mario can only go right, so he cannot walk back into an enemy |
| Over-caution | shaped | the −100 death penalty makes the agent stop before enemies | `stall` at the same x; `max_x` stuck at about 296 or 435 |
| Oscillation for progress | default (no), shaped (no) | moving back and forth | the default pays only new best x, ours is signed; `shaped_progress` ≈ (final x − start x) |
| Warp / glitch progress | both | big x jumps (area changes) | dx clip (shaped) and the 5 px rule (default); with right / right+A Mario cannot press down to enter a pipe anyway |
| Return goes up, success does not | both | the training return improves but completion and `max_x` do not | `return_up_x_flat`, `shaped_up_default_down`; always plot `max_x`, completion rate and `default_return` next to the training return |

**Videos:** at the end of every main run, record a few evaluation episodes per seed
(`render_mode="rgb_array"`). Videos stay off git (ASSETS.md). Write one qualitative note per
variant: where it dies, whether it jumps all the time, whether it hesitates.

## Protocol
1. **Algorithm: the better stage-2 algorithm**, with its stage-2 hyperparameters unchanged.
   **PROVISIONAL: PPO** until the stage-2 report decides. Reason: on this hardware PPO is about
   6–9× faster per agent step (GTX 1080: PPO 535–735 training steps/s with 8 envs, the 1M main run
   `ppo_default_1-1_s0` took 38 min incl. evaluation; DDQN 80–89 steps/s, ≈ 3.5 h per 1M), so the
   stage-3 runs and the tuning screen fit in a few node hours. This is a **compute argument, not a
   result**: if stage 2 finds DDQN clearly better, stage 3 switches to DDQN and the PPO drafts are
   dropped. Same level (1-1), same budget as the stage-2 main runs (1M, or 500k for all), same
   evaluation protocol (stage-2 README section 3; final number = last 3 eval points).
2. **Variants × seeds:** `default` and `shaped` (the `ShapingConfig` defaults), seeds 0, 1, 2.
   **The `default` arm reuses the stage-2 main runs of the chosen algorithm**: `--reward default`
   is bit-identical to the stage-2 code (checked), so only the 3 `shaped` runs are new — provided
   every other flag, the budget, the machine type (node vs GTX 1080, `--fast-layers`) and the
   evaluation protocol match. Otherwise rerun the default arm too.
3. **Run names:** `<algo>_<reward>_1-1_s<seed>`, e.g. `ppo_shaped_1-1_s0`; the reused stage-2 runs
   keep their names (`ppo_default_1-1_s<seed>`; pass `--run-name` explicitly, since the code's
   default name is `ppo_basic_...`). Tuning runs tag the algorithm field:
   `ppo-lr1e-4-b128_shaped_1-1_s10`. Heavy outputs in `runs/stage-3-reward-shaping/<run-name>/`,
   records in `public/experiments/stage-3-reward-shaping/<YYYY-MM-DD>_<slug>/`.
4. **Compute:** Alon's node runs up to 3 runs side by side (FP32), so the 3 shaped runs are one
   batch. Pilots / debugging on the GTX 1080 (≤ 100k steps).
5. **Compare on** completion rate, `max_x` (mean, median, share past 296 / 1,000 / 2,000),
   `default_return` (the common scale), steps to the milestones (eval mean `max_x` ≥ 1,000, first
   flag), variance across seeds (all 3 values, mean ± sample std). **Never on the shaped return.**
   Tool: `public/project/scripts/analyze_runs.py` (below).
6. **Optional ablations** if time allows (1 seed each, labelled exploratory): shaped without the
   stall term (`--shaping stall_penalty=0`), shaped with `--shaping death_penalty=-25`, to show
   which term matters.
7. **Limited tuning**, next section. Kept apart from the main comparison.

## Limited tuning plan (PROPOSAL)
Tune only the chosen algorithm, only on the better reward variant of step 5, only on 1-1.
**Never on 1-2** (stage 4's evaluation level), and never on the main-comparison seeds.

| | PPO (provisional) | DDQN (if stage 2 picks it) |
|---|---|---|
| Learning rate | {1e-4, **2.5e-4**, 5e-4} (linear decay to 0, as in stage 2) | {1e-4, **2.5e-4**, 5e-4} |
| Batch size | {128, **256**} (minibatch; rollout stays 8 × 128 = 1,024, so 8 or 4 minibatches per epoch) | {**32**, 64} |
| Grid | 3 × 2 = 6 configs, the stage-2 default (bold) included | 3 × 2 = 6 configs |
| Everything else | stage-2 values, same budget, same eval protocol | stage-2 values (gamma 0.99 only if the team adds it, decision 5) |

1. **Screen:** the 6 configs × **1 seed (10)** at the full budget (the lr decay depends on the
   budget, so a shorter screen would test a different schedule). Rank by the final evaluation
   (last 3 points: completion rate, then mean `max_x`).
2. **Confirm:** the best config **and** the stage-2 default config on seeds **10, 11, 12** (seed 10
   reused from the screen, so 4 new runs; 2 if the default wins the screen).
3. **Report** the screen table and the 3-seed confirmation apart from the main table, with the
   caveat that a 1-seed screen picks noise as easily as signal (stage 1: seed spread is large).
   The main comparison (step 5) is never re-run with the tuned values inside stage 3; the tuned
   config enters stage 4 only as an extra, labelled configuration.

PPO wall time (GTX 1080 measurements): screen 6 runs ≈ 4–5 h on this PC sequentially, ≈ 1.5–3 h
on the node (2 rounds of 3); confirmation ≈ 0.7–2.5 node hours. Details in
`baruh/jobs-drafts/stage-3/README.md`.

## Analysis
`public/project/scripts/analyze_runs.py` reads one or more run folders (`metrics.csv`, `eval.csv`,
`summary.json`) and writes, under `--out` only: `comparison.csv` (one row per run; also copied to
`metrics.csv`), `groups.csv` (mean / sample std / n per group, i.e. over seeds), `comparison.md`
(tables + notes, ready for the report), `comparison.png` (eval mean `max_x`, eval completion
rate, eval `default_return`, training `max_x` rolling mean; floor lines for Random and
Always-Right) and `summary.json`. numpy + matplotlib only; follows the node rules (STOP file,
`MARIO_OUT`).

```
python public/project/scripts/analyze_runs.py --out <dir> \
    default=<runs>/stage-2-dqn-vs-ppo/<...>/ppo_default_1-1_s0  default=<...>_s1  default=<...>_s2 \
    shaped=<runs>/stage-3-reward-shaping/ppo_shaped_1-1_s0  shaped=<...>_s1  shaped=<...>_s2
```

`GROUP=DIR` sets the group; without it the group is the folder name minus the seed suffix.
Pre-stage-3 runs (no `default_return` column, no `config.reward`) are read as the default reward
(`default_return := return`) and noted per run; missing columns give empty cells. Tested on the
stage-2 pilots `ppo_basic_1-1_s0_pilot100k` and `ppo_rscale15_1-1_s0_pilot100k` (pooled eval
mean `max_x` 585.5 and 544.5, matching the stage-2 README) and on shaped test runs.

## Exit criteria
1. The team has decided the items in [Decisions for the team](#decisions-for-the-team).
2. ≥ 3 seeds per variant finished at the stage-2 budget (the default arm may be the reused stage-2
   runs, Protocol step 2); one experiment record per new run in
   `public/experiments/stage-3-reward-shaping/`.
3. `public/reports/stage-3-reward-shaping/`: the `analyze_runs.py` comparison table (metrics of
   Protocol step 5, mean ± std over seeds) and the learning curves of `max_x`, completion rate and
   `default_return` for both variants.
4. The reward-hacking table above filled in from the flags, the metrics and videos, with at least
   one qualitative note per variant; the final hacking thresholds stated.
5. The tuning screen and its 3-seed confirmation, reported apart from the main comparison.
6. A one-line verdict for stage 4 and the report: which reward variant (and which tuned config, if
   any) is carried forward, and why — judged on completion and `max_x`, never the training return.
7. This README's status set to done in [`../README.md`](../README.md).

## Decisions for the team
**2026-11-23: decisions 1–4 DECIDED by Baruh** (he is the decision-maker for this stage; no team
vote). Decisions 5–8 are still open **PROPOSALS**.

| # | Decision | Status | Decided / proposed | Alternatives |
|---|---|---|---|---|
| 1 | Algorithm | ✅ **DECIDED 2026-11-23, decided by Baruh** | **run stage 3 on BOTH algorithms.** DDQN: done (3 + 3 seeds × 1M on the GTX 1080, main comparison above). PPO: `shaped` at reward scale 1/15, 3 seeds, on Alon's node (queued); its `default` arm = the stage-2 runs `alt9_ppo_rs15_s0`–`s2` (decision 3) | (earlier proposal: only the better stage-2 algorithm, PPO provisionally) |
| 2 | Shaping coefficients | ✅ **DECIDED 2026-11-23, decided by Baruh** | **the `ShapingConfig` defaults, as run**: progress 1.0 / dx clip 5 px, completion +500, death −100, stall −0.1 per frame after 240 frames, time −0.01 per frame. Fixed before the first run, never changed after looking at results | a weaker completion bonus (e.g. +100); death −50 |
| 3 | Reuse of stage-2 runs as the `default` arm | ✅ **DECIDED 2026-11-23, decided by Baruh** | **yes**, when flags, budget, machine type and eval protocol match (bit-identical code path, checked). PPO default arm = `alt9_ppo_rs15_s0`–`s2` | rerun 3 default runs with the stage-3 commit (+3 runs) |
| 4 | Reward scale for PPO | ✅ **DECIDED 2026-11-23, decided by Baruh** | **`--reward-scale 1/15` for both PPO variants** (= stage-2 decision 9). The shaped reward's one-step +500 / −100 is far larger than anything the default reward pays (±15 per step), and the unscaled default already caused a value-loss blow-up / policy collapse in the stage-2 pilot. DDQN reward stays unscaled (as run) | a smaller completion bonus (#2) |
| 5 | Tuning grid size | ⏳ open (PROPOSAL) | **lr {1e-4, 2.5e-4, 5e-4} × batch {128, 256} (PPO) / {32, 64} (DDQN) = 6 configs, 1-seed screen (seed 10), then best + default on seeds 10–12** | 3 configs (lr only, batch fixed); a 2-seed screen (12 runs); add DDQN gamma 0.99 (stage-2 decision 2) |
| 6 | Tuned on which variant | ⏳ open (PROPOSAL) | **the better variant of the main comparison** | always on `shaped` (the screen could then start in parallel with the main runs) |
| 7 | Hacking thresholds | ⏳ open (PROPOSAL) | **re-tune once after the first 3 shaped runs, then freeze** | keep the current heuristics unchanged |
| 8 | Ablations (stall off, death −25) | ⏳ open (PROPOSAL) | **only if node time is left**, 1 seed each, exploratory | 3 seeds each; skip |

## Check
```
cd public/project/src
python -m shaping.selfcheck      # about 20 s, CPU only: the reward numbers above, the CLI, both
                                 # returns logged by evaluate() and by a tiny ddqn --reward shaped run
python -m ppo_sb3.selftest       # includes a tiny ppo --reward shaped run
python -m mario_common.selfcheck # includes the hacking-flag heuristics on synthetic rows
cd ../../..
python public/project/scripts/analyze_runs.py --out <tmp> <any run folder(s)>
```
