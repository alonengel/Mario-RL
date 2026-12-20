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

**RQ3, generalization.** With the original actions, no agent trained on 1-1 or on six levels beats random play on 1-2. On seven other unseen levels, PPO trained on
1-1 only gets 1.07 times random play, on 22 levels 1.21 times, and 1.75 times when it reads an object map.
<!-- src: S4 summary; reports/stage-6-novelty/main-node-2026-11-27.md sections 1 and 2 -->

**Our innovation.** What the agent sees mattered a lot. A black sky alone brings four of five agent groups to about
random play or below, while an object map clearly beats the picture on new levels. An exact plan over small game-memory cells
finishes 1-1 in 57 of 90 episodes, and networks whose weights a language model wrote by hand in 65 of 90. Splitting the reward into goals did not help.
<!-- src: experiments/stage-7-innovation/ -->

**Main lesson.** Evaluation design mattered as much as the algorithm: PPO's 793.2 looks like learning against plain
random play (661.7), but not against random play under the same test conditions (844.6) [@machado2018]. With three seeds, noise hides effects smaller than about 240–330.

**Future work.** Learning the object map from pixels, on many levels; writing networks by hand for levels the language model cannot know. **Imitation
learning** (@sec:bg-imitation), for example DAgger [@ross2011], could show whether transfer lacks expert data.
