# Problem formulation {#sec:problem}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, condensed 2026-11-21.
Sources: public/project/src/baseline_ddqn/env.py and agent.py (pipeline, target), the installed
gym_super_mario_bros/smb_env.py 9.1.0 as summarised in public/stages/stage-3-reward-shaping/README.md
(reward terms, clip), public/project/src/shaping/rewards.py (ShapingConfig),
public/stages/stage-2-dqn-vs-ppo/README.md (gamma, episode end),
reports/stage-1-baseline/baselines-and-pilot.md (determinism, Always-Right), and the main-run
summary.json files (no step cap in training). -->

@tbl:mdp summarises the MDP that our code implements.

Table: The MDP as implemented. {#tbl:mdp}

| Element | Definition |
|---|---|
| Environment | `SuperMarioBros-1-1-v0`, `gym-super-mario-bros` 9.1.0 on `nes-py` 9.0.1 |
| State $s_t$ | $\{0,\dots,255\}^{4 \times 84 \times 84}$: last 4 agent-step frames, grayscale, resized |
| Actions | {right, right+A}, each held for 4 emulator frames |
| Reward $r_t$ | sum over 4 frames of the default (@tbl:reward-default) or the shaped (@tbl:reward-shaped) reward |
| Dynamics | deterministic emulator and reset, frame skip 4 |
| Episode end | first death or flag (one life); no step cap in training |
| Discount $\gamma$ | DDQN 0.9, PPO 0.99 |
| Train / test | 1-1 / 1-2 (zero-shot) |

## State and actions {#sec:state}
The 240×256 RGB screen is converted to grayscale (luma weights 0.2125, 0.7154, 0.0721), resized
to 84×84, and the last four agent-step frames (16 emulator frames) are stacked. Strictly this is
a **POMDP**: the emulator RAM holds sub-pixel velocity, enemy timers and the exact clock. One
frame has no velocity; four make direction and speed observable, so, as in DQN [@mnih2015], we
treat the stack as the state.

The actions are $\mathcal{A}$ = {0: right, 1: right+A}; Mario can never stop or go left. A jump
starts only when A is *pressed*, and its height grows with how long A is held, so the agent
controls jumps through the timing and length of runs of action 1. Holding right+A therefore gives
one jump: Always-Right+Jump plays like Always-Right, and both die at the first Goomba (x = 296).
<!-- src: reports/stage-1-baseline/baselines-and-pilot.md -->

## Reward: the 9.1.0 default {#sec:reward-default}
The environment sums seven terms per emulator frame (@tbl:reward-default); `nes-py` clips the sum
to [−15, +15], and the agent-step reward sums the four clipped frames.

Table: Default reward terms per emulator frame (`smb_env.py`). {#tbl:reward-default}

| Term | Value per frame |
|---|---|
| progress | $x_t - x^{max}_{t-1}$ at a new best x, else 0 (0 for jumps > 5 px: pipes, area changes) |
| time | change of the in-game clock, about −0.05 |
| score; coins | Δscore / 100; 5 per coin |
| power-up | 5 · Δmin(status, 2), negative when Mario shrinks |
| completion; death | +50 once at the flag; −25 on the (terminal) dying frame |
| **clip** | **sum clipped to [−15, +15]** |

The clip matters: death costs at most −15 and completion pays at most +15, both small next to the
roughly 3,100 progress points of a level, so they are signalled mainly through progress lost or
gained.

## Reward: our shaped variant {#sec:reward-shaped}
The shaped variant **replaces** the default reward (@tbl:reward-shaped), with no clip on the sum.

Table: Shaped reward terms per emulator frame (`ShapingConfig` defaults). {#tbl:reward-shaped}

| Term | Value | Purpose |
|---|---|---|
| progress | 1.0 per px, Δx clipped to ±5 | dense and **signed**: moving back is paid back, so it cannot be farmed |
| completion | +500 once | finishing must clearly beat dying near the flag |
| death | −100 once | not clipped away, unlike the default |
| stall | −0.1 per frame after 240 frames without a new best x | being stuck at a pipe must cost |
| time | −0.01 per frame | a weak push to move |

<!-- src: stages/stage-3-reward-shaping/README.md "shaped: our proposal" table -->

With $\Phi = x$ the progress term is $\Phi(s') - \Phi(s)$ while the clip is inactive, so it is
potential-based for $\gamma = 1$ [@ng1999]. The other terms deliberately change the incentives,
so the variant is a *different* MDP. It rules out score farming and oscillation but creates a new
risk, **suicide when stuck**: the stall term is uncapped, so stalling until the clock runs out
costs up to about −780, far more than dying (−100). @sec:res-shaping shows a pilot seed that fell
into exactly this trap.
<!-- src: stage-3 README risk table (-780 over a full clock-out, ~8,000 frames) -->

## Dynamics and episode end {#sec:dynamics}
The emulator is **deterministic**, $s_{t+1} = f(s_t, a_t)$, and so is the reset; all randomness
comes from the agent. In the stage-1 baselines each fixed policy produced 1 distinct episode out of 30, as any
deterministic policy, such as a greedy DQN, would.
<!-- src: reports/stage-1-baseline/baselines-and-pilot.md (Distinct episodes 1/30) -->

Episodes **terminate** at the first death or at the flag. The in-game clock (about 2,000 agent
steps) kills Mario when it runs out, so training needs no step cap. Evaluation caps episodes at
2,000 steps; such a cut is a **truncation**, and both algorithms bootstrap through it. The DDQN
target masks only `terminated`:
$y = r + (1 - terminated) \, \gamma \, Q_{\theta^-}(s', \arg\max_{a'} Q_\theta(s', a'))$.

## Discount and objective {#sec:objective}
Each algorithm keeps its standard discount: $\gamma = 0.9$ for DDQN (the tutorial value, an
effective horizon of 10 agent steps) and 0.99 for PPO (about 100). They optimise different
horizons, a limitation we accept to compare the algorithms "as commonly configured"
(decision 2; @sec:disc-ppo). DDQN with $\gamma = 0.99$ scored lower for every seed (@tbl:alts).
<!-- src: reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 2 (753.4 vs 1175.9) -->
Each agent maximises the discounted return of its own
reward, but our **measure of success** is reward-independent: the completion rate and the maximum
x-position per episode (max-x), on 1-1 and, zero-shot, on 1-2.
