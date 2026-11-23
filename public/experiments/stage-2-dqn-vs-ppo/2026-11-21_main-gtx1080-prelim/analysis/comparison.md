# Run comparison

Generated 2026-11-21 17:46 UTC by `public/project/scripts/analyze_runs.py`. Final evaluation = the episodes of the last 3 eval point(s) per run. Groups: mean ± sample std over runs (n in brackets when not every run has the value). Compare reward variants on `default return` (the 9.1.0 reward, the common scale), never on the training return.

## Groups

| group | runs | completion | max_x mean | max_x median | share x>1000 | default return | stall_frac | jump_frac | train best x |
|---|---|---|---|---|---|---|---|---|---|
| ddqn_default_1-1 | 3 | 0.0111 ± 0.0192 | 1018.2 ± 115.2 | 947.3 ± 161.3 | 0.511 ± 0.107 | 930.9 ± 114.2 | 0.109 ± 0.0425 | 0.489 ± 0.0314 | 3023.7 ± 237.9 |
| ppo_default_1-1 | 3 | 0 ± 0 | 641.7 ± 105.9 | 601.2 ± 273.7 | 0.189 ± 0.126 | 558.0 ± 104.5 | 0.202 ± 0.018 | 0.719 ± 0.0752 | 2548.3 ± 578.3 |

## Runs

| run | reward | steps | eval eps | completion | max_x mean | median | default return | shaped return | stall_frac | jump_frac | steps to x≥1000 | first train flag | hacking (run) | hacking (episodes) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ddqn_default_1-1_s0 | default | 1000000 | 30 | 0.0333 | 1147.6 | 1127.5 | 1059.1 | – | 0.0638 | 0.454 | 250000 | 810156 | none | stall:36;death_after_stall:16;clock_out:6;jump_spam:1 |
| ddqn_default_1-1_s1 | default | 1000000 | 30 | 0 | 980 | 816.5 | 893.9 | – | 0.114 | 0.516 | 650000 | 909848 | none | stall:37;death_after_stall:24;clock_out:8;jump_spam:1 |
| ddqn_default_1-1_s2 | default | 1000000 | 30 | 0 | 926.8 | 898 | 839.9 | – | 0.148 | 0.497 | 750000 | >1000000 | none | stall:72;death_after_stall:23;clock_out:2;jump_spam:1 |
| ppo_default_1-1_s0 | default | 1000448 | 30 | 0 | 545.7 | 297 | 463.5 | – | 0.203 | 0.643 | >1000448 | 688856 | none | stall:85;death_after_stall:48;clock_out:33;jump_spam:129 |
| ppo_default_1-1_s1 | default | 1000448 | 30 | 0 | 624.0 | 679 | 540.1 | – | 0.22 | 0.793 | >1000448 | >1000448 | none | stall:47;death_after_stall:12;jump_spam:475 |
| ppo_default_1-1_s2 | default | 1000448 | 30 | 0 | 755.3 | 827.5 | 670.2 | – | 0.184 | 0.719 | >1000448 | >1000448 | none | stall:101;death_after_stall:52;clock_out:31;jump_spam:3 |

`–` = not logged by that run (e.g. stage-3 columns in older runs). `>N` = not reached by step N (censored). Hacking flags are heuristics (`mario_common.hacking`): look at the curves / a video, they are not proof.

![curves](comparison.png)
