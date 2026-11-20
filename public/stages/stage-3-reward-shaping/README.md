# Stage 3 — Reward shaping

> **Status: prepared, starts after stage 2.** The reward code and its checks are ready
> (`public/project/src/shaping/`). No stage-3 run has been made. The algorithm is the better one
> from stage 2, so nothing here can start before the stage-2 report picks it.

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

**Still to wire up (stage-2 code owners):** a `--reward {default,shaped}` flag (plus optional
`--shaping key=value` overrides into `ShapingConfig.from_dict`) in the chosen trainer that builds
the env with `make_shaped_env`. Log `env_return`, `shaped_return` and every `shaped_components`
term per episode in `metrics.csv`, and `ShapingConfig.to_dict()` in `summary.json`.

## Reward-hacking risks to watch

| Risk | Variant | What it looks like | How to detect it |
|---|---|---|---|
| Score / coin farming | default | hitting the multi-coin brick or breaking bricks in place; stomping instead of moving | `score`/`coins` terms grow while `max_x` is flat; long episodes; video |
| Standing still / hesitating | both | waiting before a Goomba or a pipe until the clock runs out | `stall_frames` share of the episode, stall term sum, episode length near the clock limit (~8,000 frames ≈ 2,000 steps) with low `max_x` |
| Jump spam | both (jumping is free) | holding or toggling right+A all the time; it can pass one obstacle and then miss timing elsewhere | fraction of action 1 per episode (near 1.0 is suspicious); `y_pos` variance; video |
| Suicide when stuck | shaped | if a stall would cost more than −100, dying is "cheaper" (stalling until the clock runs out, ~8,000 frames, costs about −780 in stall terms plus −80 in time cost) | deaths right after long stalls; death x clustered at one spot after a stall. Mostly limited by our action set: Mario can only go right, so he cannot walk back into an enemy |
| Over-caution | shaped | the −100 death penalty makes the agent stop before enemies | the stall term fires often at the same x; `max_x` stuck at about 296 or 435 |
| Oscillation for progress | default (no), shaped (no) | moving back and forth | the default pays only new best x, ours is signed; check the progress term ≈ (final x − start x) |
| Warp / glitch progress | both | big x jumps (area changes) | dx clip (shaped) and the 5 px rule (default); with right / right+A Mario cannot press down to enter a pipe anyway |
| Return goes up, success does not | both | the training reward improves but completion and `max_x` do not | always plot `max_x`, completion rate and `env_return` next to the training return |

**Videos:** at the end of every run (and at the stage-2 checkpoints), record a few greedy
episodes per seed (`render_mode="rgb_array"`). Videos stay off git (ASSETS.md). Write one
qualitative note per variant: where it dies, whether it jumps all the time, whether it hesitates.

## Protocol
1. **Algorithm:** the better stage-2 algorithm (DDQN or PPO), with its stage-2 hyperparameters
   unchanged. Same level (1-1), same budget as the stage-2 main runs (0.5–1M agent steps), same
   evaluation protocol (greedy / diverse episodes, see stage 2).
2. **Variants × seeds:** `default` and `shaped`, seeds 0, 1, 2 (≥ 3 each). The stage-2 runs of the
   chosen algorithm can count as the `default` runs **only** if commit, hyperparameters and
   budget match (the passthrough is identical to `make_env`, see the selfcheck). Otherwise rerun.
3. **Run names:** `<algo>_<reward>_1-1_s<seed>`, e.g. `ppo_shaped_1-1_s0`. Heavy outputs in
   `runs/stage-3-reward-shaping/<run-name>/`, records in
   `public/experiments/stage-3-reward-shaping/<YYYY-MM-DD>_<slug>/`.
4. **Compute:** Alon's node runs up to 3 runs side by side (FP32), so 6 runs = 2 batches.
5. **Compare on** completion rate, `max_x` (mean, median, share past 296 / 1,000 / 2,000),
   `env_return` (the common scale), steps to each milestone, variance across seeds. Never on the
   shaped return.
6. **Optional ablation** if time allows (1 seed each, labelled exploratory): shaped without the
   stall term, shaped with `death_penalty` −25 (= the default), to show which term matters.
7. **Limited tuning** of the chosen algorithm on the better variant: learning rate and batch size,
   a few values, on separate seeds (e.g. 10, 11, 12), reported apart from the main table.
   Never tune on 1-2.

## Exit criteria
- ≥ 3 seeds per variant finished at the stage-2 budget, records in `public/experiments/`.
- Comparison table (metrics above, mean ± std across seeds) and learning curves of `max_x`,
  completion rate and `env_return` for both variants in `reports/stage-3-reward-shaping/`.
- The reward-hacking table above filled in from metrics and videos, with at least one qualitative
  note per variant.
- The tuning results, kept separate from the main comparison.
- This README's status set to done in [`../README.md`](../README.md).

## Check
```
cd public/project/src
python -m shaping.selfcheck      # about 7 s, CPU only, prints the numbers in the table above
```
