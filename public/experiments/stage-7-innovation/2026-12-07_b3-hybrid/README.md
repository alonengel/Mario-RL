# B3: PPO + DDQN hybrid

| Field | Value |
|---|---|
| Stage / author / date | stage 7 (innovation), Baruh, 2026-12-07/08 |
| Code | `innovation_eval/hybrid.py` on top of main `7518d8b`; evaluation only, CPU (Baruh's PC) |
| Pairs | `s6_ppo_nr_s{0,1,2}` with `ddqn_nstep3_dueling_s{0,1,2}`, SHA-256 checked |
| Protocol | 30 episodes, eps 0.05, mixed start 0-30, 2,000-step cap; score = mean max x |

```
python -I public/project/scripts/eval_hybrid.py       # resumable; runs analyze.py at the end
```

Action = argmax of `log pi_PPO(a|s) + beta (Q(s,a) - mean Q) / scale`; scale = that DDQN's mean |Q gap| on
its seed-2000 1-1 states (2.71, 1.91, 2.73).

## Result
Choosing beta (seed 2000, 1-1 only): 0 -> 1841, **0.5 -> 1918**, 1 -> 1799, 2 -> 1650, pure DDQN 1534. Chosen: 0.5.

Test, once, seed 1000 (mean of 3 pairs, SD in brackets, then s0 / s1 / s2):

| Level | Hybrid, beta 0.5 | PPO parent | DDQN parent | Margin over better parent | Criterion met |
|---|---|---|---|---|---|
| 1-1 | 1901 (127): 1973 / 1977 / 1754 | 1740 (225): 1771 / 1947 / 1501 | 1471 (98): 1536 / 1518 / 1358 | +162 | **no** (SD 225) |
| 1-2 | 385 (22): 361 / 391 / 404 | 368 (55): 383 / 307 / 413 | 417 (127): 321 / 561 / 370 | -32 | no |
| 1-3 | 296 (7): 290 / 303 / 297 | 296 (7): 290 / 303 / 296 | 464 (101): 560 / 358 / 473 | -168 | no |

- **Continue criterion** (the hybrid beats the better parent by more than the between-seed SD): not met. It did not say
  whose SD; `analyze.py` took the larger of the hybrid's and that parent's, written before the test ran. On 1-1
  the answer depends on this: +162 is below the PPO parent's SD (225) but above the hybrid's own (127) and above the
  SD of the paired differences (117). All 3 pairs improved on 1-1 (+202, +30, +254). On 1-2 and 1-3 no reading passes.
- **Checks:** beta 0 = the PPO parent and pure DDQN = the DDQN parent, episode by episode, everywhere; both parents
  also equal the stored node evaluations (42 checks, all true).
- **Disagreement** on 1-1 (test, hybrid's states): the parents prefer different actions in 37 / 43 / 34% of decisions, but
  at beta 0.5 the hybrid overrides PPO in only 2 / 5 / 2%: PPO is usually too sure for Q to matter.

Figure: `fig_hybrid.png`. All numbers: `summary.json`, `metrics.csv`.

## Limits
- 3 pairs, 30 episodes each; the gain on 1-1 may be noise.
- On the unseen levels the hybrid inherits PPO's behavior and does not transfer (random: 648 on 1-2, 333 on 1-3).
- Pairing by seed number is arbitrary; other pairings were not tried.
