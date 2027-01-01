# Discussion {#sec:discussion}

<!-- Rewritten 2026-11-22 (Baruh's agent); refocused on the 12-button headline 2026-12-31. 12-button rows: protocol of
experiments/stage-8-levels/2026-12-17_all-twelve-buttons (30 games of 1-1 per network, seed 1000, eps 0.05, random start 0-30,
cap 2000, DDQN greedy, PPO top action; mean of 3 networks). Older sources: S2 = reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md,
S3t = reports/stage-3-reward-shaping/tuning-2026-11-27.md, S4 = reports/stage-4-generalization/main-node-2026-11-22.md,
S6 = reports/stage-6-novelty/main-node-2026-11-27.md. Removed 2026-12-31: sec:disc-gen, sec:disc-novelty, sec:disc-state (folded into
the last paragraph of Interpretation). -->

## Interpretation {#sec:disc-interp}
With all 12 buttons, settings and state mattered more than the algorithm: on 1-1, scores span 391–2349 within DDQN and 572–1894 within PPO,
while the best of each differ by 455 on the picture and 139 on the object map (2651 against 2512). The largest effects were DDQN's exploration
schedule (tutorial decay 391, linear 916), 3-step returns with dueling (2349), PPO's reward normalisation (572 to 1568) and the map; $\gamma$ = 0.99
moved DDQN only within the seed spread (976). The 2- and 7-button warm-up agrees: shaping gave no detectable gain, and the tuned algorithms tied.
<!-- src: experiments/stage-8-levels/2026-12-17_all-twelve-buttons/summary.csv (ddqn-base-b12 916.4, ddqn-n3duel-b12 2349.4,
ddqn-grid-n3duel-b12 2651.0, ppo-nr-b12 1567.7, ppo-g09-b128-b12 1893.8); 2026-12-28_j16-tuning-rows/summary.csv (ddqn-tuteps-b12 391.3,
ppo-main-b12 571.7, ddqn-g099-b12 975.8); 2026-12-23_twelve-button-combinations/README.md (map PPO 2512); S3m/S3p summaries; @tbl:alts; comms 2026-12-09T1242 (5 fresh seeds) -->

Transfer stayed weak [@zhang2018; @cobbe2019]: every 2- or 7-button agent trained on 1-1 or six levels is below random on 1-2, and only the object map, which looks the same
everywhere, clearly beats random on new levels (1.75 times, PPO on 22 levels). Our next-state code did not beat the picture.
<!-- src: S4 summary; S6 sections 1-2; experiments/stage-7-innovation/2026-12-07_b0-recolor, 2026-12-08_b2-encoders;
stage-8-levels/2026-12-11_j2-j8-c1-scores (@tbl:levels) -->

## Why PPO needed tuning {#sec:disc-ppo}
PPO's Atari settings assume rewards clipped to ±1 and $\gamma$ = 0.99 [@mnih2015; @schulman2017; @raffin2020]. Mario's reward reaches ±15 per
frame, and with these settings 12-button PPO stays at random play (572); adaptive normalisation [@vanhasselt2016popart] fixes this.
$\gamma$ = 0.9 beat 0.99 in all six 2-button cells, and with minibatch 128 gives our best 1M-step picture PPO (1894).
<!-- src: 2026-12-28_j16-tuning-rows (ppo-main-b12 571.7; random 560.7); S2 section 3; S6 section 1; S3t / stage-3-reward-shaping/2026-11-28_node-tuning;
2026-12-17_all-twelve-buttons (ppo-g09-b128-b12 1893.8) -->

## Comparison with existing work {#sec:disc-prior}
The PyTorch tutorial [@feng2020] decays $\varepsilon$ so slowly that it is still 0.78 after 1M steps; trained this way with 12 buttons, DDQN
scores 391, below random play (561). Atari DQN anneals $\varepsilon$ linearly over the first million frames [@mnih2015], as our faster schedule does over
100k steps. Tuned, our picture DDQN (2349) and map DDQN (2651) exceed the best published Mario agent we found, vietnh1009's PPO [@vietnh2020],
at 1742 under our test, and a team member at the keyboard (1159, 40 games). Training differs: that agent has one network
per level and 7 buttons, and the human played without the test's disturbances. We also test weight-space programming [@takehi2026] on control,
against trained agents and random edits.
<!-- src: reports/stage-1-baseline/baselines-and-pilot.md (epsilon 0.779 at 1M); 2026-12-28_j16-tuning-rows (391.3);
2026-12-08_researchers/README.md (vietnh1009 1-1 network, 1742 with its own 7 buttons, episodes.csv); 2026-12-19_human-baseline (1159, 40 games) -->

## What the language model adds {#sec:disc-llm}
Its weight edits beat random edits of the same size and number of tries, and 418 of 420 that change as many decisions, so which decisions change matters.
Writing from zero, it produced our best 12-button agents on 1-1 (Opus 3030, 2 sessions; Fable 2759, 3), and Fable's repair of a basic map DDQN
passed 2 of 3 sessions (1267 to 2026 and 2227). The limits: the models know Mario, the map reads game memory, and sessions are few.
<!-- src: stage-8-levels/2026-12-13_random-edit-sizes, 2026-12-14_same-decisions-control; 2026-12-21_opus-write-from-zero (3066.0 / 2994.0; third
session stopped by the safety filter); 2026-12-23_twelve-button-combinations (Fable 2759; J13 fm12-2 2026.0, fm12-3 2226.6, base 1267.4) -->

## Practical impact {#sec:impact}
Beyond games, a controller that scores well where it was trained can fall to the level
of random actions when only the colours around it change, so a robot or vehicle policy should be tested under changed
looks, against a random baseline, before it is trusted.

## Limitations and threats to validity {#sec:disc-limits}
- **Statistics.** With 3 seeds per row only effects above about 240–330 or a seed-by-seed ordering are robust
  [@henderson2018; @agarwal2021]; a three-seed lead of separate goals vanished on five fresh seeds.
- **Hardware.** Before the MIOpen fix, same-seed reruns differed (@sec:repro; 2-button DDQN 1175.9, rerun 848.7); some
  rows ran on another day or machine.
  <!-- src: S2 section 4; S3m Reproducibility; stage-10-goals/2026-12-20_separate-goals-fresh-seeds; stage-8-levels/2026-12-28_j16-tuning-rows (other PC) -->
- **Scope and selection.** The 12-button headline uses one training level, 3 seeds and one evaluation seed. The map and the planner read game memory,
  unlike pixel agents; the language models know Mario (one Opus session located 1-1's warp pipe before its first game);
  the best PPO setting is the best of 12; weight edits share one network and 30 games.
  <!-- src: 2026-12-17_all-twelve-buttons (protocol); 2026-12-21_opus-write-from-zero (Prior knowledge); stage-3-reward-shaping/2026-11-28_node-tuning; tbl:wsp caption -->
