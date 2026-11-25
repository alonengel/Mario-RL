# PyTorch "Train a Mario-playing RL Agent" — reference report (stage 1)

**Purpose:** a precise record of what the official PyTorch Mario tutorial does and which numbers it
reports, so that our stage-1 DDQN baseline can reuse it deliberately and so that nobody compares our
numbers to theirs by accident. Everything below was read from the full tutorial source, not a summary.

**Sources**
- Rendered page: <https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html>
- Source script: <https://github.com/pytorch/tutorials/blob/main/intermediate_source/mario_rl_tutorial.py>
  (raw: `https://raw.githubusercontent.com/pytorch/tutorials/main/intermediate_source/mario_rl_tutorial.py`, 791 lines, fetched 2026-11-19)
- Authors' original full code (linked by the tutorial): <https://github.com/yuansongFeng/MadMario/>
- DDQN paper: van Hasselt, Guez, Silver, *Deep Reinforcement Learning with Double Q-learning*, <https://arxiv.org/abs/1509.06461>
- Gymnasium migration guide (quoted in the page's own warning): <https://gymnasium.farama.org/introduction/migration_guide/>

All numbers marked *computed* were computed for this report (exact arithmetic or a forward pass in our
`mario-cu126` venv: torch 2.14.0+cu126, gymnasium 1.4.0, gym-super-mario-bros 9.1.0, nes-py 9.0.1, numpy 2.5.4).

---

## 1. Environment and version pins

| Item | Tutorial |
|---|---|
| Install line | `pip install gym-super-mario-bros==7.4.0`, `tensordict==0.3.0`, `torchrl==0.3.0` |
| Other imports | `torch`, `torchvision.transforms`, `PIL`, `numpy`, legacy **`gym`** (`gym.spaces.Box`, `gym.wrappers.FrameStack`), `nes_py.wrappers.JoypadSpace`, `matplotlib` |
| Env id | `SuperMarioBros-1-1-v0` (World 1-1, full-colour "v0" ROM) |
| Make call | `gym.__version__ < '0.26'` → `make(..., new_step_api=True)`; else `make(..., render_mode='rgb', apply_api_compatibility=True)` |
| Step API used | 5-tuple `next_state, reward, done, trunc, info` (via the compatibility layer) |
| Episode end | `if done or info["flag_get"]: break` (truncation is ignored) |
| Device | `"cuda" if torch.cuda.is_available() else "cpu"` |

The rendered page itself prints the warning *"Gym has been unmaintained since 2022 and does not support
NumPy 2.0 … Please upgrade to Gymnasium"*, plus `WARN: The environment SuperMarioBros-1-1-v0 is out of
date. You should consider upgrading to version v3` and an `np.bool8` deprecation warning — i.e. the
docs build itself runs on a deprecated stack.

Their first `env.step(action=0)` prints (verbatim from the page):
```
(240, 256, 3),
 0.0,
 False,
 {'coins': 0, 'flag_get': False, 'life': 2, 'score': 0, 'stage': 1, 'status': 'small', 'time': 400, 'world': 1, 'x_pos': 40, 'y_pos': 79}
```
(The prose says the state is `[3, 240, 256]`; the actual raw array is HWC `(240, 256, 3)`.)

## 2. Action space

`JoypadSpace(env, [["right"], ["right", "A"]])` → `Discrete(2)`:

| idx | buttons | meaning |
|---|---|---|
| 0 | `right` | walk right |
| 1 | `right` + `A` | jump right |

No left, no run (`B`), no NOOP. For reference the package's built-in sets are `RIGHT_ONLY` (5 actions),
`SIMPLE_MOVEMENT` (7), `COMPLEX_MOVEMENT` (12) (*checked in 9.1.0*).

## 3. Wrappers and the exact observation pipeline

Order of application (outermost last):

```python
env = JoypadSpace(raw_env, [["right"], ["right", "A"]])
env = SkipFrame(env, skip=4)
env = GrayScaleObservation(env)         # their own class, not gym's
env = ResizeObservation(env, shape=84)  # their own class, not gym's
env = FrameStack(env, num_stack=4)      # gym.wrappers.FrameStack -> LazyFrames
```

| Stage | Output | dtype / range | Notes |
|---|---|---|---|
| raw NES frame | `(240, 256, 3)` HWC | uint8 0–255 | |
| `SkipFrame(skip=4)` | same | same | repeats the action 4 times, **sums** the 4 rewards, breaks early on `done`; returns only the last frame (no max-pooling over the last 2 frames, unlike Atari preprocessing) |
| `GrayScaleObservation` | `(1, 240, 256)` CHW tensor | **float32** 0–255 | `np.transpose(obs, (2,0,1))` → `torch.tensor(..., dtype=float)` → `torchvision.transforms.Grayscale()`; declared `observation_space` is `Box(0,255,(240,256),uint8)` (mismatch with what it returns) |
| `ResizeObservation(84)` | `(84, 84)` tensor | **float32 0–1** | `T.Resize((84,84), antialias=True)` then `T.Normalize(0, 255)` (mean 0, std 255 → divide by 255), then `.squeeze(0)`; declared space still says uint8 0–255 |
| `FrameStack(4)` | `LazyFrames` → `(4, 84, 84)` | float32 0–1 | network input shape `state_dim=(4, 84, 84)` |

So each agent step = 4 emulator frames, and the network sees the last 4 *agent-step* frames, i.e. a
window of 16 emulator frames sampled every 4th frame. Scaling to [0,1] is done in the env wrapper, not
in the network.

## 4. The `Mario` agent

The class is built up by successive subclassing (`class Mario(Mario)`); the final object has:

| Method | What it does exactly |
|---|---|
| `__init__` | builds `MarioNet(state_dim, action_dim).float()` on the device; sets ε=1, decay, min; `curr_step=0`; `save_every=5e5`; replay buffer; batch size; γ; Adam; SmoothL1; burn-in / learn_every / sync_every |
| `act(state)` | ε-greedy: with prob. ε `np.random.randint(action_dim)`; else `state.__array__()` (unwraps a `(obs, info)` tuple first) → tensor → `unsqueeze(0)` → `net(state, "online")` → `argmax`. Then **ε ← max(0.1, ε·0.99999975) on every call**, and `curr_step += 1` |
| `cache(state, next_state, action, reward, done)` | converts LazyFrames to tensors and adds `TensorDict({"state","next_state","action","reward","done"})` to `TensorDictReplayBuffer(storage=LazyMemmapStorage(100000, device=cpu))`. Stores **both** `state` and `next_state` in full (no frame de-duplication) |
| `recall()` | `memory.sample(32).to(device)`, returns `state, next_state, action.squeeze(), reward.squeeze(), done.squeeze()` (uniform sampling, no prioritisation) |
| `td_estimate(state, action)` | `Q_online(s)[arange(32), action]` |
| `td_target(reward, next_state, done)` (`@torch.no_grad`) | Double-DQN: `a' = argmax Q_online(s')`, `next_Q = Q_target(s')[arange(32), a']`, returns `r + (1 - done) · γ · next_Q` |
| `update_Q_online(td_est, td_tgt)` | `SmoothL1Loss` (Huber, β=1), `zero_grad`, `backward`, `Adam.step`; returns `loss.item()`. No gradient clipping |
| `sync_Q_target()` | hard copy `target.load_state_dict(online.state_dict())` |
| `save()` | `torch.save({"model": net.state_dict(), "exploration_rate": ε}, save_dir/f"mario_net_{int(curr_step // save_every)}.chkpt")` (no optimizer state, no replay buffer) |
| `learn()` | in this order: if `curr_step % sync_every == 0` → sync; if `curr_step % save_every == 0` → save; if `curr_step < burnin` → `(None, None)`; if `curr_step % learn_every != 0` → `(None, None)`; else recall → td_estimate → td_target → update; returns `(td_est.mean().item(), loss)` |

Note that `curr_step` is incremented in `act()`, so every counter (burn-in, sync, save, learn) counts
**agent steps** (= 4 frames each), called "experiences" in the code comments.

## 5. Network architecture (`MarioNet`)

Two identical, **completely separate** CNNs: `self.online` and `self.target`; target is initialised from
online and all its parameters get `requires_grad = False`. `forward(input, model)` dispatches on the
string `"online"` / `"target"`. The constructor raises unless H = W = 84.

Layer shapes for input `(B, 4, 84, 84)` and 2 actions (*computed with a forward pass*):

| # | Layer | Output shape | Parameters |
|---|---|---|---|
| 1 | `Conv2d(4, 32, k=8, s=4)` + ReLU | `(B, 32, 20, 20)` | 4·32·64 + 32 = **8,224** |
| 2 | `Conv2d(32, 64, k=4, s=2)` + ReLU | `(B, 64, 9, 9)` | 32·64·16 + 64 = **32,832** |
| 3 | `Conv2d(64, 64, k=3, s=1)` + ReLU | `(B, 64, 7, 7)` | 64·64·9 + 64 = **36,928** |
| 4 | `Flatten` | `(B, 3136)` | 0 |
| 5 | `Linear(3136, 512)` + ReLU | `(B, 512)` | 3136·512 + 512 = **1,606,144** |
| 6 | `Linear(512, 2)` | `(B, 2)` | 512·2 + 2 = **1,026** |
| | **Total per network** | | **1,685,154** |

- `MarioNet` total (online + frozen target): **3,370,308** parameters, of which **1,685,154** are trainable.
- 95.3 % of the parameters are in the first FC layer (3136→512).
- With other action sets the head changes only: 5 actions → 1,686,693; 7 actions (`SIMPLE_MOVEMENT`) → 1,687,719; 12 actions (`COMPLEX_MOVEMENT`) → 1,690,284 per network.
- This is the Nature-DQN torso (Mnih et al. 2015) with 2 outputs. No dueling head, no batch norm.

## 6. Hyperparameters

| Name (code) | Value | Meaning | Where used |
|---|---|---|---|
| `skip` | 4 | action repeat; reward summed over repeated frames | `SkipFrame` |
| resize | 84×84 | spatial size of each frame | `ResizeObservation(shape=84)`, checked in `MarioNet` |
| `num_stack` | 4 | frames per observation | `FrameStack` |
| action set | 2 (`right`, `right+A`) | discrete actions | `JoypadSpace` |
| `exploration_rate` | 1.0 (start) | ε for ε-greedy | `act` |
| `exploration_rate_decay` | 0.99999975 | multiplicative ε decay **per `act()` call** | `act` |
| `exploration_rate_min` | 0.1 | ε floor | `act` |
| replay capacity | 100,000 transitions | `LazyMemmapStorage(100000)` on CPU (memory-mapped file) | `cache` |
| `batch_size` | 32 | minibatch size | `recall`, `td_estimate`, `td_target` |
| `gamma` | 0.9 | discount factor | `td_target` |
| optimizer | Adam, `lr=0.00025` | default betas/eps, no weight decay | `update_Q_online` |
| loss | `SmoothL1Loss()` | Huber loss, β = 1 | `update_Q_online` |
| `burnin` | 1e4 agent steps | no learning before this step count | `learn` |
| `learn_every` | 3 agent steps | one gradient update per 3 env steps | `learn` |
| `sync_every` | 1e4 agent steps | hard target-network copy period (≈ 3,333 gradient updates) | `learn` |
| `save_every` | 5e5 agent steps | checkpoint period | `learn`, `save` |
| `episodes` | 40 (run in the docs) | training loop length; text recommends **≥ 40,000** | main loop |
| logging period | every 20 episodes + last | `logger.record` | main loop |
| moving-average window | last 100 episodes | smoothing of all logged metrics | `MetricLogger.record` |

## 7. Training loop

```python
mario = Mario(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=save_dir)
logger = MetricLogger(save_dir)          # save_dir = checkpoints/<timestamp>
for e in range(40):
    state = env.reset()                  # (obs, info) tuple under the 0.26 API; act/cache unwrap it
    while True:
        action = mario.act(state)
        next_state, reward, done, trunc, info = env.step(action)
        mario.cache(state, next_state, action, reward, done)
        q, loss = mario.learn()
        logger.log_step(reward, loss, q)
        state = next_state
        if done or info["flag_get"]:
            break
    logger.log_episode()
    if e % 20 == 0 or e == 39:
        logger.record(episode=e, epsilon=mario.exploration_rate, step=mario.curr_step)
```

One environment, fully synchronous: act → step → store → (maybe) update, every step. `trunc` is
read but never used, and it is not stored as `done` either.

## 8. `MetricLogger`

- **Per step** (`log_step`): adds reward to the episode return, +1 to episode length, and — only `if loss:`
  (a learning step that returned a truthy loss) — adds loss and mean Q, and counts loss steps.
- **Per episode** (`log_episode`): appends episode return, length, mean loss, mean Q (0 if no learning
  step happened in the episode; loss and Q rounded to 5 decimals).
- **Per record** (`record`): means over the **last 100 episodes** of return, length, loss and Q (rounded to
  3 decimals); prints one line to stdout; appends a fixed-width row to `save_dir/log` with columns
  `Episode, Step, Epsilon, MeanReward, MeanLength, MeanLoss, MeanQValue, TimeDelta, Time`.
- **Plots** (matplotlib, regenerated on every `record`): `reward_plot.jpg`, `length_plot.jpg`,
  `loss_plot.jpg`, `q_plot.jpg` — each the moving-average curve vs. record index (not vs. steps).
- Not recorded: x-position, level completion / `flag_get` rate, evaluation episodes with ε = 0, seeds, FPS.

## 9. Their printed sample output (verbatim, rendered page)

```
Using CUDA: True

Episode 0 - Step 471 - Epsilon 0.9998822569175251 - Mean Reward 977.0 - Mean Length 471.0 - Mean Loss 0.0 - Mean Q Value 0.0 - Time Delta 3.359 - Time 2026-11-06T20:34:15
Episode 20 - Step 4077 - Epsilon 0.9989812691314297 - Mean Reward 684.714 - Mean Length 194.143 - Mean Loss 0.0 - Mean Q Value 0.0 - Time Delta 28.198 - Time 2026-11-06T20:34:44
Episode 39 - Step 7554 - Epsilon 0.9981132818582383 - Mean Reward 670.425 - Mean Length 188.85 - Mean Loss 0.0 - Mean Q Value 0.0 - Time Delta 27.617 - Time 2026-11-06T20:35:11
```
`Total running time of the script: (1 minutes 0.211 seconds)` (whole page incl. setup).

How to read it:
- **No learning happened at all.** 40 episodes = 7,554 agent steps < `burnin` = 10,000, so `learn()`
  never ran an update: loss and Q are exactly 0.0 and the policy is random (ε ≈ 0.998).
  "Mean Reward ≈ 670" is therefore the return of a **random 2-action policy** under the *old* reward.
- ε values match `0.99999975^steps` exactly (*computed*: 0.99988226, 0.99898127, 0.99811328).
- Throughput of their docs-build machine: steps 471→7,554 took 3.359+28.198+27.617 ≈ 59 s, about
  **126 agent steps/s ≈ 500 emulator frames/s**, one env, with no gradient updates.
- Mean episode length ≈ 189 agent steps ≈ 755 frames.

## 10. Claims about training length and compute

- In-page: *"In this example we run the training loop for 40 episodes, but for Mario to truly learn the ways
  of his world, we suggest running the loop for at least 40,000 episodes!"*
- No wall-clock, GPU, or learning-curve numbers are given for a real run, and no trained-agent result
  (e.g. completion of 1-1) is reported. The page shows a GIF of a playing Mario only.

*Computed implications*:
- ε reaches 0.1 after ln(0.1)/ln(0.99999975) = **9,210,339 `act()` calls** ≈ 36.8 M emulator frames
  (ε = 0.5 after 2,772,588 calls).
- At their observed ~189 steps/episode, 40,000 episodes ≈ 7.6 M agent steps → ε ≈ e^(−1.9) ≈ **0.15**
  at the end: the recommended run never even reaches the ε floor. (Episodes get longer as the agent
  improves, so this is a rough lower bound on steps.)
- 7.6 M steps / `learn_every` 3 ≈ 2.5 M gradient updates at batch 32.
- At our measured GTX 1080 env speed (1,332 frames/s ≈ 333 agent steps/s with skip 4, single env), the
  update demand is ≈ 111 updates/s at batch 32 — far below the 556 upd/s the GTX 1080 sustains.
  7.6 M agent steps ≈ 6.3 h of pure env time per seed on one core. **Measured, a whole training step
  is about 4× slower:** the stage-1 pilot trained at about 80 agent steps/s on the GTX 1080, and the
  stage-2 runs at 120–130 on the RX 7900 XTX. So 7.6 M steps take about 26 h (GTX 1080) or 17 h
  (7900 XTX) per seed. The emulator is about a quarter of a training step on the GTX 1080 and about
  40% on the 7900 XTX (Alon, comms 2026-11-24T1110); the rest is the agent (action selection, replay
  buffer, updates).

## 11. Known caveats and bugs

1. **Legacy `gym` API.** Depends on `gym` (unmaintained since 2022, incompatible with NumPy 2) plus
   `apply_api_compatibility=True` / `new_step_api=True` shims. Our stack (Gymnasium 1.x, NumPy 2.5) cannot run it as-is.
2. **String version compare.** `gym.__version__ < '0.26'` is a lexicographic string comparison
   (e.g. `'0.3' < '0.26'` is `False`); it works only by accident for the versions they tested.
3. **`render_mode='rgb'`** is not a valid Gymnasium render mode (`'rgb_array'` / `'human'`).
4. **Prose vs code mismatch.** The text says *"we share feature generator `features` across Q_online and
   Q_target, but maintain separate FC classifiers"*; the code builds two fully independent CNNs and
   shares nothing. The code is correct DDQN; the prose is stale.
5. **γ = 0.9** is short-horizon (effective horizon ≈ 10 agent steps ≈ 40 frames); standard DQN uses 0.99.
   Probably chosen because the old reward is dense per-frame x-progress.
6. **ε decays per `act()` call**, not per episode or per update, and needs ≈ 9.2 M calls to reach 0.1 (§10).
7. **Truncation ignored.** `trunc` is never used; `done` alone is stored, and the loop also breaks on
   `flag_get` without marking it terminal in the buffer.
8. **Replay memory is huge.** Observations are float32 in [0,1] and both `state` and `next_state` are
   stored: 2 × 4·84·84 × 4 B = 225,792 B per transition → **≈ 22.6 GB** for 100k transitions (memmapped
   to disk via `LazyMemmapStorage`). Storing uint8 cuts this 4× (≈ 5.6 GB); storing single frames and
   rebuilding stacks cuts it to ≈ 0.7 GB.
9. **Declared observation spaces are wrong** (claim uint8 0–255, actually float32, 0–255 then 0–1).
10. **`if loss:`** in `log_step` would silently drop a step whose loss is exactly 0.0 (harmless in practice).
11. **Sample output shows an untrained agent** (§9); none of its numbers describe learning.
12. Checkpoints omit optimizer state and the replay buffer, so a resumed run is not a faithful continuation.
13. No seeding anywhere (`env.reset()` without `seed`, no `torch`/`numpy` seeds) → not reproducible.
14. `torchrl` warns at import (`failed to set start method to spawn`) on the docs build; the
    `tensordict`/`torchrl` 0.3.0 pins are old relative to torch 2.14.

## 12. Porting to our stack

Target: Python 3.13, torch 2.14, gymnasium ≥ 1.0 (1.4.0 in our venv), gym-super-mario-bros 9.1.0,
nes-py 9.0.1, NumPy 2.x. Verified in the `mario-cu126` venv unless noted.

| # | Tutorial | Our stack | Change |
|---|---|---|---|
| 1 | `import gym`, `gym.Wrapper`, `gym.spaces.Box` | `import gymnasium as gym` | replace imports; drop the `gym.__version__` branches |
| 2 | `make(..., render_mode='rgb', apply_api_compatibility=True)` | `gym_super_mario_bros.make("SuperMarioBros-1-1-v0", render_mode="rgb_array")` (or `"human"`) — verified | no compatibility shim needed: the env is natively Gymnasium |
| 3 | `env.reset()` → `(obs, info)` tuple, unwrapped ad hoc in `act`/`cache` | `obs, info = env.reset(seed=seed)` | seed every run; delete the `first_if_tuple` / `isinstance(state, tuple)` hacks |
| 4 | `next_state, reward, done, trunc, info` (shimmed) | native `obs, reward, terminated, truncated, info` | store `terminated` as the bootstrap mask; end the episode on `terminated or truncated` |
| 5 | `SkipFrame` breaks on `done` | same class on `gym.Wrapper` | break on `terminated or truncated`; keep summing rewards (optionally max-pool last 2 frames) |
| 6 | custom `GrayScaleObservation` (torchvision) | `gymnasium.wrappers.GrayscaleObservation(env, keep_dim=False)` — note lowercase **s** in *Grayscale* | returns HxW uint8 |
| 7 | custom `ResizeObservation` (torchvision, outputs float 0–1) | `gymnasium.wrappers.ResizeObservation(env, shape=(84, 84))` | **requires OpenCV (`cv2`)** — raises `DependencyNotInstalled` in our cu126 venv; Alon's venv has `opencv-python-headless`. It is now listed in `requirements-common.txt`; the baseline still defaults to a small torch resize wrapper so every machine gets the same frames (verified working with `F.interpolate(..., antialias=True)`). Keep uint8; divide by 255 inside the network |
| 8 | `gym.wrappers.FrameStack(env, num_stack=4)` → `LazyFrames` | `gymnasium.wrappers.FrameStackObservation(env, stack_size=4)` | returns a plain `np.ndarray` `(4, 84, 84)` uint8 (verified); no `__array__()` calls needed |
| 9 | `nes_py.wrappers.JoypadSpace` | unchanged in nes-py 9.0.1 (used by `smoke_test.py`) | none |
| 10 | Old reward: per-frame x-delta + clock penalty + death −15, clipped ±15 | **New 9.1.0 reward**: progress only at a new best x, plus the clock penalty, score/coin/power-up terms, death −25 and flag +50, total clipped to ±15 per emulator frame (−60 to +60 per agent step with skip 4); breakdown in `info["reward_components"]` (keys observed: `progress, time, score, coins, powerup, completion, death`), plus `reward_total_unclipped` / `reward_total_clipped`; `reward_range = (-15, 15)` | **Their reward numbers (e.g. "Mean Reward 670–977") are NOT comparable to ours.** Report x-progress, `flag_get` rate and return under our own reward only |
| 11 | `torchrl.TensorDictReplayBuffer` + `LazyMemmapStorage` (tensordict/torchrl 0.3.0) | not in our requirements | replace with a plain NumPy/torch **uint8 ring buffer** (preallocated arrays for obs, action, reward, terminated; ideally single-frame storage); removes two dependencies and the 22.6 GB float32 footprint |
| 12 | `torchvision.transforms` | not needed after #6–#8 | drop `torchvision` / `PIL` from the hot path |
| 13 | `info["flag_get"]` break | still present in 9.1.0 info (plus `clear`, `is_stage_over`, `death`, `x_pos_max`, …) | use `flag_get` / `clear` for the completion metric |
| 14 | `env.spec.max_episode_steps` not used | 9.1.0 spec reports `max_episode_steps = 9999999` | the in-game 400-tick clock ends episodes; add our own `TimeLimit`/stall cut-off if needed and treat it as `truncated` |
| 15 | MetricLogger writes `log` + JPG plots under `checkpoints/<ts>` | listener job rules (Alon's spec) | write only under the output dir (`{out}` / `MARIO_OUT`), emit `metrics.csv` + `summary.json`, poll for a `STOP` file, no downloads |
| 16 | single CUDA device, default convs | GTX 1080 (CUDA) and 7900 XTX (ROCm) | on ROCm use Alon's `fast_layers.BlockConv` for the strided convs, FP32 (no AMP), fused Adam (`Adam(..., fused=True)`) |
| 17 | 40 episodes, one env | emulator bound | run seeds side by side (≈ 0.3 GB RAM per env process); ≥ 3 seeds per config per our conventions |

Hyperparameter decisions we must make explicitly (not port blindly): γ (0.9 vs 0.99), ε schedule
(per-step decay to 0.1 over ~9.2 M steps is far longer than our budget; a linear schedule over a fixed
number of steps is easier to reason about), action set (2 vs `SIMPLE_MOVEMENT`), and replay capacity.

## 13. What we reuse as-is

- The DDQN update exactly as written: online-argmax / target-evaluate TD target, Huber loss, Adam 2.5e-4,
  hard target sync every 10k agent steps, 1 update per 3 steps, batch 32, 10k burn-in.
- The Nature-DQN CNN (1,685,154 parameters per network for 2 actions) — already used by
  `public/project/scripts/smoke_test.py` for the GPU benchmark.
- The preprocessing recipe: skip 4 (sum reward) → grayscale → 84×84 → stack 4.
- The MetricLogger idea (100-episode moving averages of return, length, loss, Q), extended with
  x-progress, completion rate and steps/s, written as `metrics.csv`.
