# Results {#sec:results}

<!-- Restructured 2026-12-31 (Baruh's agent): the 12-button results are the headline; stages 1-6 (2 and 7 buttons) are a compact warm-up.
Sources (every number below has a src comment; paths under public/):
  B12 experiments/stage-8-levels/2026-12-17_all-twelve-buttons (summary.csv, episodes.csv for flags, runs.csv, README)
  J16 experiments/stage-8-levels/2026-12-28_j16-tuning-rows ; J17 experiments/stage-8-levels/2026-12-29_j17-pixram-row
  CMB experiments/stage-8-levels/2026-12-23_twelve-button-combinations (summary.csv, J13, J14)
  HUM experiments/stage-8-levels/2026-12-19_human-baseline ; PUB experiments/stage-8-levels/2026-12-08_researchers (episodes.csv, viet 1_1, cond ours)
  OPZ experiments/stage-8-levels/2026-12-21_opus-write-from-zero ; F12 experiments/stage-8-levels/2026-12-18_fable-twelve-buttons
  S1  experiments/stage-1-baseline/2026-11-19_baselines-1-1/ ; S2 reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md (seed_stats.json)
  S3m/S3p reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md, ppo-node-2026-11-24.md ; S3t reports/stage-3-reward-shaping/tuning-2026-11-27.md
  S4  reports/stage-4-generalization/main-node-2026-11-22.md ; S6 reports/stage-6-novelty/main-node-2026-11-27.md
The removed stage-2 figure (fig_stage2_node.png), the stage-3 and stage-4 tables and the 2-button weight-editing table are in the stage reports. -->

Unless stated, a score is the mean furthest x-position on 1-1 (flag at x = 3161) of the final network over 30 games (seed 1000,
5% random presses, a random start of 0–30 random presses, a cap of 2,000 decisions; DDQN greedy, PPO top action), averaged over 3
networks (seeds); "SD" is the standard deviation over networks (@sec:eval).
<!-- src: B12 README (Protocol); J16 / J17 README (Protocol) -->

## The non-learning floor {#sec:res-floor}
No non-learning policy completes 1-1. With all 12 button combinations, random play reaches **561** (0 of 30 games finish). With the
2 tutorial buttons it reaches 844.6 under the same perturbations (661.7 without them), and Always-Right dies at the first Goomba (x = 296).
<!-- src: B12 other-sources/random-12-buttons-1-1-to-1-3.csv (560.67, completion 0.0); S1 (661.7, 296); S4 summary.json references (844.57) -->

## 12-button results on 1-1 {#sec:res-b12}
@tbl:b12 gives every main agent trained and scored with the environment's full list of 12 button combinations (`COMPLEX_MOVEMENT`),
next to three yardsticks: random play, a team member at the keyboard, and the best published Mario agent we found.

Table: 12 buttons, level 1-1. Learners: 1M agent steps; DDQN with γ = 0.9 and ε linear to 0.05 by 100k steps ("fast ε"), PPO with
γ = 0.99 and reward ÷ 15, unless stated. Flags = finished games. The person played without random starts or random presses; the published
agent uses its own 7 buttons and one network trained on 1-1. Map and planner rows read game memory. {#tbl:b12}

| Agent | Settings | 1-1 | SD | Flags |
|---|---|---|---|---|
| Random play | – | 561 | – | 0 / 30 |
| Team member, keyboard | 40 games, practice included | 1159 | – | 1 / 40 |
| Published PPO [@vietnh2020] | 7 buttons, 1 network | 1742 | – | 6 / 30 |
| DDQN | tutorial ε (0.78 at 1M) | 391 | 68 | 0 / 90 |
| DDQN | fast ε | 916 | 237 | 0 / 90 |
| DDQN | fast ε, γ 0.99 | 976 | 333 | 0 / 90 |
| DDQN | fast ε, 3-step, dueling | 2349 | 68 | 43 / 90 |
| PPO | stage-2 settings, minibatch 256 | 572 | 156 | 0 / 90 |
| PPO | reward normalisation, no ÷ 15 | 1568 | 213 | 3 / 90 |
| PPO | γ 0.9, minibatch 128 | 1894 | 43 | 29 / 90 |
| DDQN, object map | 3-step, dueling | 2651 | 253 | 61 / 90 |
| PPO, object map | reward normalisation | 2512 | 92 | 53 / 90 |
| DDQN, picture + 5 numbers | 3-step, dueling | 2439 | 86 | 50 / 90 |
| Cell planner | 5 numbers | 1366 | 38 | 3 / 90 |
| Map DDQN repaired by Fable 5.2 | 1 network (1267), 3 sessions | 1595 / 2026 / 2227 | – | 4 / 10 / 11 of 30 |
| Written from zero, Opus 5.5 | map, 2 sessions | **3030** | 51 | 57 / 60 |
| Written from zero, Fable 5.2 | map, 3 sessions | 2759 | 253 | 68 / 90 |
| Three hand-set rules | map | 1807 | – | 4 / 30 |

<!-- src: random B12 other-sources (560.67); person HUM (1,159, 1 of 40); published PUB episodes.csv viet 1_1 cond ours (1741.8, 6 flags of 30) and README lines 19-20;
DDQN tutorial eps / gamma 0.99 / PPO stage-2 settings: J16 summary.csv (391.3 / 67.9, 975.8 / 332.6, 571.7 / 156.2, 0 flags each);
fast eps 916.4 / 236.9, 3-step dueling 2349.4 / 68.4, PPO nr 1567.7 / 213.4, PPO g0.9 mb128 1893.8 / 42.6 (seeds 10-12), map DDQN 2651.0 / 253.2, planner cells-fine-b12 1365.5 / 37.7:
B12 summary.csv (1-1 plain); flags from B12 episodes.csv (flag_get, 1-1 plain): 0, 43, 3, 29, 61, 3 of 90; settings from B12 runs.csv (ppo-nr: --normalize-reward, no reward scale;
ppo-g09-b128: reward scale 1/15, gamma 0.9, batch 128); map PPO 2531.8 / 2592.8 / 2411.9 (mean 2512.2, SD 92.0), flags 15 + 19 + 19: CMB summary.csv;
picture + 5 numbers: J17 (2439.3 / 85.8, 50 of 90); Fable repair: CMB J13 (base ddqn-grid-base-b12_s0 1267.4; fm12-1 1595.0 fails the 2-SE rule, fm12-2 2026.0 and fm12-3 2226.6 pass);
Opus OPZ (3066.0, 2994.0; 29 + 28 of 60); Fable CMB summary.csv wsp-z12-1..3 (2609.2 / 2616.2 / 3051.2; 21 + 19 + 28); three rules CMB (1807.4, 4 flags) -->

**Tuning mattered more than the algorithm.** Each learner spans more than 1,300 points across its own settings: DDQN from 391 to 2349,
PPO from 572 to 1894. With the settings first agreed for the two-button study, DDQN reaches 916 and PPO stays at random play (572).
The exploration schedule, 3-step returns, reward normalisation and PPO's discount with a smaller minibatch each moved a learner by 500
points or more, while the best tuned DDQN and PPO are 456 apart (43 and 29 of 90 games finished); γ = 0.99 for DDQN stayed within the
seed spread. These two agents (2349, 1894) beat both the person (1159) and the published agent (1742).
<!-- src: tbl:b12 rows (J16, B12); J16 README ("gamma 0.99 alone is within the seed spread of the base DDQN") -->

**The object map helped both networks, and the model-written networks are best on 1-1.** Reading the 13 × 16 object map in place of the
picture, DDQN rose from 2349 to 2651 and PPO with reward normalisation from 1568 to 2512; giving the picture the planner's 5 numbers
added only 90, about one SD. The two networks that Claude Opus 5.5 wrote by hand reach 3030 and finish 57 of 60 games, and Fable's three
reach 2759, above every trained agent. Three limits apply: they read the object map, the models may know 1-1 from their own training,
and Opus ran only 2 sessions because the model's own safety filter stopped the third before it wrote anything.
<!-- src: B12 (2349.4 -> map 2651.0; ppo-nr-b12 1567.7 -> map 2512.2 CMB); J17 README (+90, "about one SD"); OPZ (void sessions, prior knowledge); CMB -->

**Qualitative analysis.** Both Opus networks press "down" on the fourth pipe and leave it near x = 2,616, a warp that skips about half of
the level and all its pits; one session wrote down where the pipe leads before its first game. At the other end, one tutorial-ε DDQN
network stands still until the 2,000-decision cap in 21 of its 30 games. A black sky (@sec:res-innovation) shows which agents depend on the look of the level.
<!-- src: OPZ "How the two networks win"; J16 episodes/ddqn-tuteps-b12_s1.csv (21 of 30 games end_reason max_steps, hack_flags stall;clock_out) -->

## Warm-up with two buttons (stages 1–6) {#sec:res-warmup}
Stages 1–6 used the tutorial's {right, right+A} and, in places, 7 buttons (`SIMPLE_MOVEMENT`), with 3 seeds × 1M steps per arm. Scores
use the last 3 evaluation points of training (30 games), as mean ± SD over seeds (@tbl:alts).

Table: Two- and seven-button agents on 1-1 (stages 2–6, 3 seeds each). One change at a time from the agreed settings; flags =
finished games in the final window; 1-2 = zero-shot score (random play 648.2). {#tbl:alts}

| Agent | 1-1 | Flags | 1-2 |
|---|---|---|---|
| DDQN, agreed (γ 0.9, fast ε) | 1175.9 ± 91.8 | 0 / 90 | 448 |
| DDQN, tutorial ε / γ 0.99 | 657.7 ± 141.1 / 753.4 ± 226.9 | – | – |
| DDQN, 3-step + dueling | 1770.9 ± 159.6 | 11 / 90 | 417 |
| DDQN, 7 buttons | 1532.9 ± 115.0 | 2 / 90 | 365 |
| PPO, reward ÷ 15 (agreed) / ÷ 1 | 793.2 ± 207.7 / 637.5 ± 145.2 | 0 / 90 | 390 |
| PPO, reward normalisation | 1863.2 ± 293.3 | 23 / 90 | 368 |
| PPO, γ 0.9, minibatch 128 | **1922.1 ± 179.8** | 22 / 90 | 412 |

<!-- src: S2 section 2 table and groups.csv (1175.9, 657.7, 753.4, 1532.9, 793.2, 637.5); 7-button flags S2 readings; 1-2: S4 node_stage4_stats.json
(447.5, 390.4, 364.9) and experiments/stage-6-novelty/2026-11-30_node-groups-1-3, 2026-11-30_node-follow-ups, stage-3-reward-shaping/2026-11-28_node-tuning
(README tables: 1770.9, 1863.2, 1922.1, flags 11 / 23 / 22, 1-2 417 / 368; minibatch-128 PPO on seeds 10-12, its 1-2 of 412 from experiments/stage-8-levels/2026-12-08_researchers/README.md); 648.2 = random on 1-2, S4 -->

### Algorithm comparison {#sec:res-stage2}
With the agreed settings DDQN beat PPO with every seed (+382.7, 95% CI [+153.1, +570.2]); PPO was at the random level (844.6).
Unscaled, every PPO seed collapsed (entropy near 0); dividing the reward by 15 removed the collapse.
<!-- src: S2 sections 1-3; seed_stats.json "ddqn_main - ppo_main_rs15 (PRIMARY)", ppo_stability (entropy 0.000-0.006 unscaled) -->

### Tuning {#sec:res-tuning}
Every agreed-ε DDQN seed beat every seed of the other schedules, and γ = 0.99 was worse for all three seeds. Seven buttons gave the
largest single gain (+357.0). Learning rate × batch size left DDQN flat (largest gain +106.9, below the 130.4 SD of a difference).
<!-- src: S2 section 2 readings 1-3; S3t section 1 (sd_of_difference_of_two_3run_means 130.4, +106.9) -->

### Reward shaping {#sec:res-shaping}
A shaped reward (@tbl:reward-shaped) gave no detectable difference with 3 seeds (DDQN −185.3 [−566.0, +86.3], PPO −11.9
[−359.5, +372.1]) and no reward hacking; in a 100k-step pilot one PPO seed learned to die early.
<!-- src: S3m sections 1-3; S3p sections 1-2; reports/stage-3-reward-shaping/pilot-2026-11-20.md summary -->

### Zero-shot transfer to 1-2 {#sec:res-gen}
No network reached the flag on 1-2, and every group mean was below random play there. Top-action PPO became a fixed policy (86 of 90
games equal to holding right + jump), and the 7-button DDQN, the best on 1-1 in that test, kept only 23% of its progress.
<!-- src: S4 summary and section 2; node_stage4_stats.json (episodes_equal_always_right_jump, ratio 0.23) -->

### Novelty studies {#sec:res-novelty}
Reward normalisation fixed PPO's collapse (637.5 → 1863.2, ahead of DDQN with every seed), but not its transfer. Augmentation, random
starts and sticky actions each cost DDQN 314–408 on 1-1 without a proven gain on 1-2.
<!-- src: S6 sections 1-2; stats.json contrasts_1-1 B1 / B1', A (-313.8 to -407.6), contrasts_stage4 -->

### Later settings {#sec:res-later}
For PPO, γ = 0.9 beat 0.99 in all six learning-rate × minibatch settings (by 263 to 1101; the best cell is best-of-12). For DDQN,
3-step returns mattered most; the same settings rerun gave only 848.7. On five fresh seeds the best DDQN and PPO tie (1774.9 ± 87.9
and 1734.7 ± 64.2), and 5M steps about doubled both from their 1M level.
<!-- src: stage-3-reward-shaping/2026-11-28_node-tuning; stage-6-novelty/2026-11-30_node-groups-1-3 (rerun 848.7); stage-2-dqn-vs-ppo/2026-11-27_node-5M (849 / 810 at 1M, 1707.6 / 1904.7 at 5M);
comms alon/comms/to-baruh/2026-12-09T1242_batch1-results.md (5 fresh seeds, training score) -->

## Our innovation: changing the state {#sec:res-innovation}
The learners above see four gray frames: 28,224 pixels, although from one exact game state an action leads to only a few next states.
We therefore changed what the agent sees.

**Looks or layout?** On 1-1 with a black sky (same layout and physics), the best picture DDQN falls from 2349 to 467 and PPO with
γ = 0.9 from 1894 to 623 (12 buttons), while the map DDQN keeps 2651. With 2 buttons, four of five groups fell to about random play.
<!-- src: B12 summary.csv / README (ddqn-n3duel-b12 dark_sky 467.1, ppo-g09-b128-b12 623, map unchanged 2651); experiments/stage-7-innovation/2026-12-07_b0-recolor/README.md -->

**Predicting the next state.** A frozen encoder trained to predict its own next code from the code and the action
[@schwarzer2021; @bardes2022] gives PPO 32 numbers. With 12 buttons PPO on this code scores 1599 (9 networks: 3 encoders × 3 seeds)
against 1300 on an autoencoder code [@ha2018], and 591 with a black sky; the code mostly tracks the camera rather than Mario.
With 2 buttons it was the best small code on average (1686, 59 of 270 games finished), but not better than the picture (1872).
<!-- src: B12 (ppo-enc-next 1,599, black sky 591); CMB (encoder-decoder PPO 1,300; J14: "the 32 numbers follow the camera position");
experiments/stage-7-innovation/2026-12-08_b2-encoders/README.md (9 networks per kind; top action 1686 vs picture 1872; finishes 59 / 25 / 19 of 270) -->

**Planning on a small state space.** Without a network, we grouped game-memory states (x, y, speed, in the air, nearest enemy) into
cells, counted transitions during 1M steps of play and solved the table by value iteration. With 2 buttons, fine cells finish 57 of 90
games (2606 ± 40); with 12 buttons the same planner drops to 1366. The four table learners we ran on the object map, on our code and on
DINOv2 features (12 rows) stay at 533–742 on 1-1, close to random play.
<!-- src: experiments/stage-7-innovation/2026-12-08_b4-exact-solver/README.md; B12 (box solver 2,606 -> 1,365); CMB "What it shows" 1 (12 planner rows 533-742) -->

**Many levels, and a map instead of the picture.** We fixed a split before any result: 22 training levels and 7 test levels (2-1, 3-3,
4-2, 5-1, 6-2, 6-4, 7-1). Normalised PPO trained for 10M steps with 7 buttons, and a control got the same training on 1-1 only.

Table: Training on many levels (PPO: 7 buttons, 10M steps; DDQN: 2 buttons, 1M steps; final networks, 30 games per level, 3 seeds).
"Test levels" = mean over the 7 unseen levels of distance divided by random play's with the same buttons; 1.00 = random. {#tbl:levels}

| Agent | Sees | Trained on | 1-1 | Test levels |
|---|---|---|---|---|
| DDQN, 3-step + dueling | map | 1-1 | 2264 ± 155 | 1.23 ± 0.07 |
| PPO (control) | picture | 1-1 | 2182 ± 229 | 1.07 ± 0.07 |
| PPO | picture | 22 levels | 2041 ± 64 | 1.21 ± 0.07 |
| PPO | colour picture | 22 levels | 2315 ± 341 | 1.22 ± 0.11 |
| PPO | map | 22 levels | **2576 ± 234** | **1.75 ± 0.16** |

<!-- src: experiments/stage-8-levels/2026-12-11_j2-j8-c1-scores, 2026-12-10_master-table; control j8-metrics/one22; map DDQN: comms 2026-12-09T1243 -->

On new levels the map helps more than the extra levels: every 22-level map seed beats every picture seed, while the 22 levels alone missed
our rule fixed beforehand (weakest 22-level seed 1.131, best control 1.138). With 12 buttons the 22-level map agent is still our best
trained agent there (693). The map is privileged information.
<!-- src: experiments/stage-8-levels/2026-12-11_j2-j8-c1-scores (rule, 1.131 / 1.138); B12 (22 levels, map: new levels 693) -->

**A language model edits the weights.** Following @takehi2026, a Claude model got one trained network, a scoring tool and the rules of
the game in a sealed folder, and changed weights by hand, without gradients or a search over values; a session passes if its 30 final
games beat the unedited network by more than 2 standard errors. On the basic 12-button map DDQN (1267), Fable passed 2 of 3 sessions
(@tbl:b12), and no random edit of the same size passed. On the 12-button picture DDQN (830) the repairs were small (Opus 939, 0 of 3 pass;
Fable 962, 1 of 3 narrowly), and 200k more training steps left no detectable head start. With 2 buttons every session gained on 1-1
(Opus +131 to +202, Fable +208 to +429), but none helped on 1-2.
<!-- src: CMB J13 (1267.4; fm12-2 / fm12-3 pass; "No random control passes"); B12 (wsp-opus-b12 938.8, o12 0 of 3; repair then training 851.5 vs no edit 905.7, "no detectable benefit");
F12 (wsp-fable-b12 961.7; f12-3 passes narrowly, f12-1 / f12-2 do not); experiments/stage-8-levels/2026-12-11_j2-j8-c1-scores, 2026-12-12_j3-fable-scores (2-button gains) -->

**A language model writes the whole network** that reads the object map [@takehi2026]. Every weight starts at 0, and the model writes them
as readable rules such as "pit edge ahead: press jump". The bar, fixed beforehand, is a three-rule network, also hand-written, that jumps at a wall, an enemy or a pit.

Table: Networks that read the object map, 12 buttons (30 games per level and network). "New levels" = mean distance on the 7 test levels. {#tbl:zero}

| Network | 1-1 | New levels |
|---|---|---|
| Written by Opus 5.5 (2 sessions) | **3030** | 511 |
| Written by Fable 5.2 (3 sessions) | 2759 | 632 |
| Three hand-set rules | 1807 | **728** |
| DDQN trained on 1-1 (3 networks) | 2651 | 487 |
| Random play | 561 | 285 |

<!-- src: OPZ (3,066.0 / 2,994.0; new levels 504 / 518, mean 511); CMB summary.csv (Fable 2609.2 / 2616.2 / 3051.2, new levels 632; three rules 1807.4 / 727.6);
B12 (map DDQN 2,651 / 487; random 561 / 285) -->

Both Opus networks and Fable's first beat the bar on 1-1 by more than two standard errors (7.4, 6.6 and 4.2), and Fable's other two score 2616 and 3051 against the bar's 1807, but on new levels the three rules go furthest, and the
warp pipe that lifts the Opus networks exists only on 1-1. With 2 buttons, Fable's three networks also beat their bar (2765 ± 255 against
1891, 65 of 90 games finished). 200k training steps lowered all four hand-written networks we tried to 432–581 on 1-1. On our 32-number
code, written networks beat random play only provisionally (1998; 458 with a black sky), since they replay a route.
<!-- src: OPZ (+1,258.6 / +1,186.6, SE 169.5 / 180.8; "On new levels the shortcut does not exist"); F12 (z12-1 4.16 SE); CMB ("Training ruins the hand-written networks", J14 1,998 / 458, "a remembered route");
experiments/stage-8-levels/2026-12-20_write-from-zero-three-attempts (2908.3 / 2470.4 / 2915.5; bar 1891; 65 of 90) -->

**Separate goals.** We split the reward into parts that add up to it (staying alive, progress, points, a correction for the ±15 limit),
learned one value per part [@sutton2011; @juozapaitis2019] and pressed the button with the best sum. A three-seed lead of 56 points became
17 points behind (SE 19) on five fresh seeds, the only ones that counted by a rule fixed beforehand: no gain.
<!-- src: experiments/stage-10-goals/2026-12-18_separate-goals, 2026-12-19_separate-goals-squared-loss, 2026-12-20_separate-goals-fresh-seeds -->
