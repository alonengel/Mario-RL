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
| State $s_t$ | $\{0,\dots,255\}^{4 \times 84 \times 84}$: last 4 agent-step frames, grayscale, resized; or the object map (@sec:objmap) |
| Actions | the 12 `COMPLEX_MOVEMENT` button combinations (@sec:state), each held for 4 emulator frames |
| Reward $r_t$ | sum over 4 frames of the default (@sec:reward-default) or the shaped (@tbl:reward-shaped) reward |
| Dynamics | deterministic emulator and reset, frame skip 4 |
| Episode end | first death or flag (one life); no step cap in training |
| Discount $\gamma$ | DDQN 0.9; PPO 0.99 (stage 2, and with adaptive reward normalisation) or 0.9 (12-button tuning, @sec:tuning) |
| Train / test | 1-1 / 1-2 and other levels (zero-shot) |

## State and actions {#sec:state}
The 240×256 RGB screen is converted to grayscale, resized to 84×84, and the last four agent-step
frames are stacked. Strictly this is a **POMDP** (the RAM holds sub-pixel velocity, enemy timers and
the clock), but four frames make direction and speed observable, so, as in DQN [@mnih2015], we treat
the stack as the state. $\mathcal{A}$ is the full NES controller, the 12 `COMPLEX_MOVEMENT`
combinations: nothing, right, right+A, right+B, right+A+B, A, left, left+A, left+B, left+A+B, down,
up (A jumps, B runs). A jump starts only when A is *pressed*, and its height grows with how long A is
held. The warm-up studies used {right, right+A}, as in the PyTorch tutorial [@feng2020], and 7 combinations.
<!-- src: experiments/stage-8-levels/2026-12-17_all-twelve-buttons/README.md (--actions complex12);
gym_super_mario_bros/actions.py COMPLEX_MOVEMENT; reports/stage-1-baseline/baselines-and-pilot.md -->

### Alternative state: the object map {#sec:objmap}
Some agents see, in place of pixels, a 13×16
grid of 16×16-pixel blocks below the score bar, each one of 4 kinds (empty, solid, enemy, Mario),
for the last 4 frames. It is read from game memory every frame, so it is deterministic. There are
$4^{832} = 2^{1{,}664}$ possible maps against $256^{28{,}224} = 2^{225{,}792}$ possible pictures. The map
is privileged information that a camera could not provide.
<!-- src: project/src/object_grid/grid.py (read_grid(ram), 13x16, classes 0-3, block buffer and enemy slots);
reports/final/talk/ten-minute-final/README.md (4^832 = 2^1,664; 256^28,224 = 2^225,792) -->

## Reward: the 9.1.0 default {#sec:reward-default}
Per emulator frame, `smb_env.py` adds **progress** ($x_t - x^{max}_{t-1}$ at a new best x, 0 for
jumps over 5 px), **time** (the clock change, about −0.05), score/100, 5 per coin, a power-up term,
+50 once at the **flag** and −25 at **death**; `nes-py` clips the sum to **[−15, +15]**, and the
agent-step reward sums the four clipped frames. So death costs at most −15 and completion at most
+15, small next to the roughly 3,100 progress points of a level.
<!-- src: smb_env.py; the full term table is in reports/stage-1-baseline/pytorch-tutorial-reference.md and
stages/stage-3-reward-shaping/README.md (cut from the body under PAGE-PLAN.md, 2026-11-24) -->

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
potential-based for $\gamma = 1$ [@ng1999]; for our $\gamma < 1$ it adds $(1-\gamma)x$ per step,
rewarding being further right. The other terms make it a *different* MDP, which stops score farming
but risks **suicide when stuck**: a clock-out costs about −860 (−780 stall, −80 time), dying −100.
<!-- src: stage-3 README risk table (-780 over a full clock-out, ~8,000 frames) -->

## Dynamics and episode end {#sec:dynamics}
The emulator and its reset are **deterministic**, $s_{t+1} = f(s_t, a_t)$: in stage 1 each fixed
policy produced 1 distinct episode out of 30.
<!-- src: reports/stage-1-baseline/baselines-and-pilot.md (Distinct episodes 1/30) -->

Episodes **terminate** at the first death or the flag; the in-game clock (about 2,000 agent
steps) ends the rest, so training needs no step cap. The 2,000-step evaluation cap is a
**truncation**; in training it would bootstrap (the DDQN target masks only `terminated`).

## Discount and objective {#sec:objective}
Each algorithm keeps its starting point's discount: $\gamma = 0.9$ for DDQN (the tutorial's; DQN
used 0.99; horizon about 10 agent steps) and 0.99 for PPO (about 100), a mismatch we accept to compare
them "as commonly configured" (decision 2; @sec:disc-ppo, @tbl:alts).
<!-- src: reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 2 (753.4 vs 1175.9) -->
Each agent maximises its own return, but our **measure of success** is reward-independent: the
completion rate and the maximum x-position per episode (max-x; flag at x = 3,161).
<!-- src: flag x = 3,161: best training max_x in runs/stage-2-dqn-vs-ppo/main-gtx1080/*/summary.json (as in 01-overview.md) -->
