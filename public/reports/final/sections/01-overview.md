# Overview {#sec:overview}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, condensed 2026-11-21.
Every number has a src note; anything not measured yet is a visible [[TBD: ...]].
Citations: [@key] -> ../references.md (same keys in ../references.bib). -->

## Goal and motivation {#sec:goal}
We train agents to play level 1-1 of *Super Mario Bros.* (NES, 1985) from raw pixels in the
`gym-super-mario-bros` 9.1.0 environment [@kauten2018], then test zero-shot on level 1-2.
Platformers are a hard test for deep reinforcement learning (RL): the agent sees only pixels, the
goal (the flag, about 3,100 x-pixels away) is sparse, a jump decides survival tens of frames
later, and in our setting one mistake ends the episode. These properties made Atari games a
benchmark [@bellemare2013; @mnih2015], and Mario adds a natural generalization test because the
same mechanics return on new levels [@cobbe2019; @kirk2023]. We ask three questions:
<!-- src: flag at x ~3,100: stages/stage-3-reward-shaping/README.md; best training max_x 3,161 in
runs/stage-2-dqn-vs-ppo/main-gtx1080/*/summary.json -->

1. **Algorithm.** With the same step budget, does Double DQN [@vanhasselt2016] or PPO
   [@schulman2017] learn 1-1 better, and more reliably across seeds?
2. **Reward.** Does a shaped reward learn faster than the default one without reward hacking?
3. **Generalization.** Do agents trained on 1-1 transfer to 1-2, an underground level with a
   different palette and layout?

## Scope {#sec:scope}
Level 1-2 is never used for training, tuning or checkpoint selection. Actions are the two-action
set {right, right+A} of the PyTorch Mario tutorial [@feng2020]. Each run gets 1M agent steps (4M
emulator frames), three seeds per configuration, on consumer GPUs; DQN used 50M frames per Atari
game [@mnih2015], so our results describe the low-budget regime. Success is level completion and
x-progress, never the training return, and every seed is reported, because even the random
policy's mean max-x ranges from 558.2 to 793.9 across three seeds [@henderson2018; @agarwal2021].
<!-- src: reports/stage-1-baseline/baselines-and-pilot.md (Random s0-s2, 30 episodes each) -->

The work ran in four experimental **stages**: (1) non-learning baselines and the DDQN port,
(2) DDQN vs PPO, (3) reward shaping and tuning, and (4) zero-shot transfer. The stage-2 protocol
fixes its open settings as nine numbered **decisions** (for example decision 2, the DDQN discount,
and decision 8, the PPO evaluation mode). Each alternative was tested with three seeds before the
team fixed them; the stage-2 main runs use the agreed settings on one GPU. The stage-3 result is
**preliminary**, because two of its settings still await team approval.
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (decisions 1-9, decided 2026-11-22);
reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md; reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md -->

## Contributions {#sec:contributions}
1. **A reproducible port** of the tutorial's Double DQN to the current stack (Gymnasium 1.x, the
   9.1.0 reward, correct truncation handling), with self-tests, and the finding that the
   tutorial's printed numbers come from an untrained policy (@sec:bg-mario).
2. **A controlled DQN-vs-PPO comparison** on 1-1 (@sec:fairness, @sec:res-stage2). Double DQN
   reaches a final mean max-x of 1175.9 ± 91.8 against 793.2 ± 207.7 for PPO, every DDQN seed is
   ahead of every PPO seed, and DDQN stays ahead when PPO samples its actions. Every open setting
   was tested with three seeds first; scaling PPO's reward by 1/15 removes a policy collapse, and a
   7-action set lifts DDQN to 1532.9 ± 115.0.
   <!-- src: reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md (summary, sections 1-3) -->
3. **A reward-shaping study with reward-hacking checks**, both variants scored on a common scale
   (@sec:res-shaping). For DDQN, the shaped reward scores 832.8 ± 224.3 against 1018.2 ± 115.2 for
   the default one. That gap is within DDQN's run-to-run noise, measured on 13 runs with one
   setting, and no reward hacking was flagged. A pilot shows that an uncapped stall penalty can make
   an early death optimal.
   <!-- src: reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md (summary) -->
4. **A zero-shot 1-1 → 1-2 test** that reads each agent against random play, which also drops on
   1-2 (mean max-x 844.6 → 648.2 under our protocol). No agent transfers: on 1-2 every agent is
   below random play, and PPO's top-action policy turns into a single fixed action (@sec:res-gen).
   <!-- src: reports/stage-4-generalization/main-node-2026-11-22.md (summary) -->

@sec:background covers background, @sec:problem the MDP and @sec:method the methodology;
@sec:results, @sec:discussion and @sec:conclusion give the results, discussion and conclusion.
