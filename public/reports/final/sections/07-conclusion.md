# Conclusion {#sec:conclusion}

<!-- Rewritten 2026-11-22 (Baruh's agent); updated the same day to the agreed stage-2 settings and the
node main runs; stage 3 and 4 updated 2026-11-23. Numbers from @sec:results (S2 = reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md,
S3m = reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md, S4 = reports/stage-4-generalization/main-node-2026-11-22.md). -->

**RQ1, algorithms.** With the settings fixed in advance, Double DQN reached 1175.9 ± 91.8 against 793.2 ± 207.7 for
PPO (+382.7, CI [+153.1, +570.2]), ahead with every seed. With stronger settings the two tie: on five fresh seeds the best DDQN
scores 1774.9 and the best PPO 1734.7. Which algorithm looks better
therefore depends on the settings and the training length.
<!-- src: S2 summary and sections 1-4; reports/stage-6-novelty/main-node-2026-11-27.md section 1;
reports/stage-3-reward-shaping/tuning-2026-11-27.md findings -->

**RQ2, reward shaping.** No detectable difference with 3 seeds (DDQN −185.3, PPO −11.9, both within the
run-to-run noise), and no reward hacking flagged.
<!-- src: S3m summary; S3p = reports/stage-3-reward-shaping/ppo-node-2026-11-24.md summary; S3 -->

**RQ3, generalization.** No agent trained on 1-1 or on six levels transfers: on 1-2 every group mean is below random play.
Training on 22 levels gives 1.21 times random play on seven unseen levels with the picture and 1.75 times with an object map.
<!-- src: S4 summary; reports/stage-6-novelty/main-node-2026-11-27.md sections 1 and 2 -->

**Our innovation.** What the agent sees mattered more than the algorithm. A black sky alone brings four of five agent groups to about
random play or below, while an object map is the only input that clearly helps on new levels. An exact plan over small game-memory cells
finishes 1-1 in 57 of 90 episodes, and a network whose weights a language model wrote by hand in 24 of 30.
<!-- src: experiments/stage-7-innovation/ -->

**Main lesson.** Evaluation design mattered as much as the algorithm: a protocol-matched random reference decides whether an
agent looks like it learned anything, and with three seeds, noise hides effects smaller than about 240–330.

**Future work.** Learning the object map from pixels, on many levels; more attempts at writing networks by hand. **Imitation
learning** (@sec:bg-imitation), for example DAgger [@ross2011] on several levels, could show whether expert data
is what transfer lacks.
