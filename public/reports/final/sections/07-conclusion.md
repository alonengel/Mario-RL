# Conclusion {#sec:conclusion}

<!-- Rewritten 2026-12-31 (Baruh's agent) around the 12-button headline. Every 1-1 number below: final network,
30 games per network, seed 1000, eps 0.05, random start 0-30 random presses, cap 2000 decisions, DDQN greedy,
PPO top action, mean of 3 networks unless stated. Records: experiments/stage-8-levels/ (S17 = 2026-12-17_all-twelve-buttons,
S23 = 2026-12-23_twelve-button-combinations, S28 = 2026-12-28_j16-tuning-rows, H = 2026-12-19_human-baseline,
R = 2026-12-08_researchers, O = 2026-12-21_opus-write-from-zero). -->

We trained Double DQN and PPO to play level 1-1 of *Super Mario Bros.* with all 12 NES button combinations, and read
every score against three yardsticks: random play (561), a team member at the keyboard (1159, 40 games) and the best
published Mario agent we found, vietnh1009's PPO (1742 under our test) [@vietnh2020].
<!-- src: S23 result table (random 561, keyboard 1,159); H (all 40 games: 1,159); R README line 20 (1,742) -->

**RQ1: tuning, not the algorithm, decided.** Untuned, neither learner beats random play (561): DDQN with the tutorial's
exploration schedule scores 391 and PPO 572. Tuned, both pass the human and the published agent: DDQN with fast
exploration, 3-step returns and a dueling head reaches 2349, and PPO with $\gamma$ = 0.9 and minibatch 128 reaches 1894.
<!-- src: S28 summary.csv (ddqn-tuteps-b12 391.3, ppo-main-b12 571.7); S17 summary.csv (ddqn-n3duel-b12 2349.4,
ppo-g09-b128-b12 1893.8) -->

**Innovation 1: the object map.** Replacing the picture with a small map of objects read from game memory lifts both
learners: DDQN from 2349 to 2651 and PPO with reward normalisation from 1568 to 2512. The map is privileged state, so
these agents are not comparable with pixel agents.
<!-- src: S17 summary.csv (ddqn-grid-n3duel-b12 2651.0, ppo-nr-b12 1567.7); S23 result table (map PPO, rewards rescaled 2,512) -->

**Innovation 2: a language model edits and writes networks.** Repairing the trained basic map DDQN (1267), Claude
Fable passed the pre-set bar in 2 of 3 sessions, reaching 2026 and 2227. Writing map networks from zero, with no
training, Opus scored 3030 (2 sessions; the third was stopped by the model's safety filter) and Fable 2759
(3 sessions), against 1807 for our 3 hand-set rules.
<!-- src: S23 J13 table (1,267.4 -> 2,026.0 and 2,226.6; fm12-1 below the bar) and summary.csv (Fable 2609.2, 2616.2,
3051.2 -> 2,759; rules 1,807.4); O and S23 result table (Opus 3,030, 2 of 3) -->

**RQ2 and RQ3 (warm-up, two buttons).** Reward shaping gave no detectable gain, and no pixel agent beat random play
on level 1-2; on unseen levels the object map helped most.
<!-- src: reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md summary; reports/stage-4-generalization/main-node-2026-11-22.md
summary; @tbl:levels; S23 result table (map rows highest x random on new levels) -->

A black sky cuts the basic DDQN from 916 to 281, and the cell planner over game-memory cells reaches 1366.
<!-- src: S17 summary.csv (ddqn-base-b12 plain 916.4, dark_sky 281.1; cells-fine-b12 1365.5) -->

**Main lesson.** A score means little alone: read it against random play, a human and a published agent. With three
seeds, effects below about 240–330 stay hidden [@henderson2018; @agarwal2021].
<!-- src: reports/final/sections/06-discussion.md, limitations (240–330 with 3 seeds) -->

**Future work.** Learn the object map from pixels, so that its gains no longer need game memory; and ask a language
model to write networks for games it does not know.
<!-- src: S23 limits (map rows read game memory; AI sessions may know Mario from training) -->
