# Run comparison

Generated 2026-11-20 12:27 UTC by `public/project/scripts/analyze_runs.py`. Final evaluation = the episodes of the last 3 eval point(s) per run. Groups: mean ± sample std over runs (n in brackets when not every run has the value). Compare reward variants on `default return` (the 9.1.0 reward, the common scale), never on the training return.

## Groups

| group | runs | completion | max_x mean | max_x median | share x>1000 | default return | stall_frac | jump_frac | train best x |
|---|---|---|---|---|---|---|---|---|---|
| default | 3 | 0 ± 0 | 523.7 ± 74.2 | 425.2 ± 222.4 | 0.05 ± 0.05 | 445.7 ± 70.7 | 0.179 ± 0.0475 | 0.54 ± 0.201 | 2203 ± 831.8 |
| shaped | 3 | 0 ± 0 | 461.6 ± 111.0 | 296.8 ± 0.289 | 0.05 ± 0.05 | 370.5 ± 121.6 | 0.152 ± 0.0363 | 0.365 ± 0.356 | 1799 ± 666.6 |

## Runs

| run | reward | steps | eval eps | completion | max_x mean | median | default return | shaped return | stall_frac | jump_frac | steps to x≥1000 | first train flag | hacking (run) | hacking (episodes) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppo_default_1-1_s0_pilot100k | default | 100352 | 20 | 0 | 585.5 | 682 | 505.6 | – | 0.217 | 0.432 | >100352 | >100352 | none | stall:33;death_after_stall:11;clock_out:8 |
| ppo_default_1-1_s1_pilot100k | default | 100352 | 20 | 0 | 441.4 | 296.5 | 367.7 | – | 0.126 | 0.417 | >100352 | 100288 | none | stall:22;death_after_stall:9;clock_out:7 |
| ppo_default_1-1_s2_pilot100k | default | 100352 | 20 | 0 | 544.2 | 297 | 463.8 | – | 0.193 | 0.772 | >100352 | >100352 | none | stall:7;death_after_stall:5;clock_out:2;jump_spam:71 |
| ppo_shaped_1-1_s0_pilot100k | shaped | 100352 | 20 | 0 | 498.6 | 297 | 408.3 | 319.9 | 0.144 | 0.206 | >100352 | >100352 | none | stall:33;death_after_stall:14;clock_out:7 |
| ppo_shaped_1-1_s1_pilot100k | shaped | 100352 | 20 | 0 | 549.3 | 297 | 468.6 | 403.2 | 0.192 | 0.773 | >100352 | >100352 | none | stall:19;death_after_stall:4;jump_spam:82 |
| ppo_shaped_1-1_s2_pilot100k | shaped | 100352 | 20 | 0 | 336.8 | 296.5 | 234.5 | 117.9 | 0.121 | 0.118 | >100352 | >100352 | none | stall:10;death_after_stall:8;clock_out:7 |

`–` = not logged by that run (e.g. stage-3 columns in older runs). `>N` = not reached by step N (censored). Hacking flags are heuristics (`mario_common.hacking`): look at the curves / a video, they are not proof.

![curves](comparison.png)
