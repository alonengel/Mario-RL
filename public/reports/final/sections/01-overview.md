# Overview {#sec:overview}

<!-- Draft, stage 5; reframed 2026-12-31 on the 12-button study (Baruh's decision). Author: Baruh (agent).
Every number has a src note. Citations: [@key] -> ../references.md (same keys in ../references.bib). -->

## Goal and motivation {#sec:goal}
We train agents to play level 1-1 of *Super Mario Bros.* (NES, 1985) in the `gym-super-mario-bros` 9.1.0
environment [@kauten2018] with all 12 button combinations (`COMPLEX_MOVEMENT`). Platformers are a hard test for deep reinforcement learning (RL): the agent
sees only pixels, the flag (x = 3161) is a sparse goal, and one mistake ends the game [@bellemare2013; @mnih2015];
new levels test generalization [@cobbe2019; @kirk2023]. Three yardsticks frame every score: random play (561), a team member at the keyboard (1159 over 40 games) and the best published
Mario agent we found, vietnh1009's PPO [@vietnh2020] (1742). We ask:
<!-- src: experiments/stage-8-levels/2026-12-17_all-twelve-buttons/README.md (random 561); 2026-12-19_human-baseline/README.md (1,159, 40 games);
2026-12-08_researchers/README.md and episodes.csv (vietnh1009 1-1 network, own 7 buttons: 1,742); flag x 3,161: same README -->

1. **Algorithm and tuning.** How far do the course algorithms, Double DQN [@vanhasselt2016] and PPO
   [@schulman2017], reach with 12 buttons when tuned, against the yardsticks?
2. **Reward and state.** Does changing the reward, or showing an object map instead of the picture, help?
3. **Generalization.** Do agents trained on 1-1 transfer to unseen levels?
4. **Language models.** Can a language model repair a trained network, or write one from zero?

## Scope {#sec:scope}
Headline numbers use one protocol (@sec:eval): the final network, 30 games of 1-1 per network (seed 1000,
$\epsilon$ = 0.05, a random start of 0–30 random presses, a cap of 2000 decisions), DDQN greedy and PPO top
action, and each row is the mean of three networks (seeds) unless stated. Success is distance, never the training return [@henderson2018; @agarwal2021]. Seven test levels (2-1, 3-3, 4-2,
5-1, 6-2, 6-4, 7-1) were fixed beforehand and never used for tuning; only the six-level PPO agent trained on two of them (2-1, 4-2), and its new-level scores leave those two out.
<!-- src: experiments/stage-8-levels/2026-12-28_j16-tuning-rows/README.md (protocol); 2026-12-17_all-twelve-buttons/README.md (new levels) -->

Stages 1–6 were our warm-up, with the two buttons {right, right+A} of the PyTorch Mario tutorial
[@feng2020]; a 7-button study followed. Their settings, fixed as numbered **decisions**, carried into the
12-button study (stage 8 onward).
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (decisions 1-9); reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md;
reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md -->

## Contributions {#sec:contributions}
1. **A reproducible port** of the tutorial's Double DQN to Gymnasium 1.x and the 9.1.0 reward, with self-tests (@sec:ddqn).
2. **A 12-button tuning ladder** for both algorithms (@sec:results): DDQN rises from 391 with the
   tutorial's exploration to 2349 with fast exploration, 3-step returns and dueling; PPO from 572 to 1894
   ($\gamma$ = 0.9, minibatch 128). Both pass the human and vietnh1009.
   <!-- src: experiments/stage-8-levels/2026-12-28_j16-tuning-rows/summary.csv (391.3, 571.7, 975.8; 916.4, 1,567.7, 1,893.8);
   2026-12-17_all-twelve-buttons/README.md (2,349) -->
3. **A change of state:** an object map read from game memory (privileged information) lifts DDQN to 2651 and PPO to 2512.
   <!-- src: experiments/stage-8-levels/2026-12-23_twelve-button-combinations/README.md -->
4. **Language-model networks:** Fable repaired a trained map DDQN in two of three sessions (1267 to 2026
   and 2227), and networks written from zero reach 3030 (Opus, 2 sessions) and 2759 (Fable, 3 sessions).
   <!-- src: experiments/stage-8-levels/2026-12-23_twelve-button-combinations/README.md (J13 fm12-1..3; Fable 2,759);
   2026-12-21_opus-write-from-zero/README.md (3,030; third session stopped by the safety filter) -->
5. **A generalization test** on 1-2 and seven unseen levels, against random play.
   <!-- src: experiments/stage-8-levels/2026-12-17_all-twelve-buttons/README.md (new levels, x random) -->
6. **The warm-up studies** (stages 1–6): DDQN vs PPO, reward shaping and transfer to 1-2.
   <!-- src: reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md; reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md;
   reports/stage-4-generalization/main-node-2026-11-22.md -->
