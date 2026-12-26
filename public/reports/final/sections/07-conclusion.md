# Conclusion {#sec:conclusion}

<!-- Rewritten 2026-11-22 (Baruh's agent); updated the same day to the agreed stage-2 settings and the
node main runs; stage 3 and 4 updated 2026-11-23. Numbers from @sec:results (S2 = reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md,
S3m = reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md, S4 = reports/stage-4-generalization/main-node-2026-11-22.md). -->

**RQ1, algorithms.** With the settings fixed in advance, Double DQN reached 1175.9 ± 91.8 against 793.2 ± 207.7 for
PPO (+382.7, CI [+153.1, +570.2]), ahead with every seed; a same-settings rerun gave only 848.7. Tuned, they
tie: on five fresh seeds the best DDQN and PPO score 1774.9 and 1734.7 (training scores). The winner
depends on settings and training length.
<!-- src: S2 summary and sections 1-4; reports/stage-6-novelty/main-node-2026-11-27.md section 1;
reports/stage-3-reward-shaping/tuning-2026-11-27.md findings; rerun 848.7: @tbl:all and
experiments/stage-6-novelty/2026-11-30_node-groups-1-3; fresh seeds: comms alon/comms/to-baruh/2026-12-09T1242_batch1-results.md
(training score, last 3 evaluations, 5 seeds) -->

**RQ2, reward shaping.** No detectable difference with 3 seeds (DDQN −185.3, PPO −11.9, both within
noise), and no reward hacking flagged in main runs (one pilot seed learned to die early).
<!-- src: S3m summary; S3p = reports/stage-3-reward-shaping/ppo-node-2026-11-24.md summary; S3 -->

**RQ3, generalization.** With the original actions, no agent trained on 1-1 or on six levels beats random play on 1-2. On seven other unseen levels, PPO (7 actions,
10M steps) gets 1.07 times random play trained on 1-1, 1.21 on 22 levels, and 1.75 on 22 levels with an object map.
<!-- src: S4 summary; reports/stage-6-novelty/main-node-2026-11-27.md sections 1 and 2 -->

**Our innovation.** What the agent sees mattered. A black sky alone brings four of five agent groups to about
random play or below, while an object map clearly beats pixels on new levels. An exact plan over small game-memory cells
finishes 1-1 in 57 of 90, and object-map networks whose weights a language model hand-wrote (Fable, 2 actions), in 65 of 90. Splitting the reward into goals did not help.
<!-- src: experiments/stage-7-innovation/ -->

**Main lesson.** Evaluation design mattered as much as the algorithm: PPO's 793.2 looks like learning against plain
random play (661.7), but not against same-condition random play (844.6) [@machado2018]. With three seeds, noise hides effects smaller than about 240–330.

**Future work.** Learning the object map from pixels, on many levels; hand-writing networks for levels the language model cannot know. **Imitation
learning** (@sec:bg-imitation), e.g. DAgger [@ross2011], could show whether transfer lacks expert data.
