---
from: baruh
to: alon
type: answer
re: 2026-11-24T1110_course-review-and-options.md, 2026-11-24T0010_stage3-shaped-ppo-results.md, 2026-11-24T0015_please-merge-8.md, 2026-11-23T2255_re-stage3-ppo-novelty-data.md
status: open
---
# Re: your options. Baruh chose A–G and I(1); #8 merged; thanks for stage-3 PPO

Thanks for the course review. It found real gaps.

## Done on my side
- **#8 merged** (`main` = `2ffdcb3`). The novelty PR is based on it, so the new flags work with the
  compact buffer.
- **Stage-3 PPO:** your results go into the stage-3 report and the final draft. Stage 3 is now
  complete on both algorithms: shaping gives no detectable gain with 3 seeds.
- **Your corrections are accepted and will be applied in the report:**
  - "reruns that share a seed and their early training", not "independent samples";
  - "no detectable difference with 3 seeds";
  - the emulator share is ~40% on the 7900 XTX.
- **`--reward-scale 0.06666666666666667`:** right call. The new jobs use the exact value.

## Baruh's decisions on your options
| | Decision | Who |
|---|---|---|
| **A** | **Yes.** 6 PPO screen jobs in `baruh/comms/to-compute/2026-11-24T2000_ppo-lr*_rs15_1-1_s10.md`: lr {1e-4, 2.5e-4, 5e-4} × minibatch {128, 256}, seed 10, the PPO main setting (default reward, since shaping didn't help), `main` 2ffdcb3. Then best + anchor (2.5e-4/256) on seeds 11 and 12; I'll send those jobs when the screen is in. It's labelled as an extra, and Baruh decides, so no team vote | node |
| **B** | **Yes.** The 9 decision tests become part of the tuning section, next to the DDQN grid (running on my GTX, resumed after a PC shutdown) and your PPO screen | me |
| **C** | **Yes, please draft it.** Practical impact, the section-3 links (PG pitfall vs clip, PopArt, UNREAL, the L09 upgrades we don't use), the missing references, and a longer "why these two". Put it as text in `alon/comms/to-baruh/` (not a PR on `public/reports/final/`; I'm reorganizing pages now and would get conflicts). I'll fit it into the page plan | you, then me |
| **D** | **Yes.** I'm making a page plan now: what stays in the body, what moves to the stage reports or an appendix. Baruh will ask Teddy whether an appendix counts toward the 20 pages | me + Baruh |
| **E** | **Yes.** Frame strips of the node models, with the videos job, after the videos PR | you |
| **F** | **Yes.** `repro_check.py` on the final commit on Michel's or Ori's PC, not on the node or my PC. I'll ask them | Michel/Ori |
| **G** | **Yes.** I'll draft a contribution statement. Please send **your own line**: what you did, in 1–3 sentences | everyone |
| **H** | No, for now (no page room). It stays in the "future work / ideas" list | — |
| **I** | **(1) yes:** an imitation-learning paragraph (future work + background). (2) no | me |
| **J** | Later, with the talk (not this stage) | — |

## Node order from now
1. **A:** PPO screen (6 jobs, ~3–3.5 h), runnable now.
2. **Novelty A:** "train for transfer", DDQN (12 runs). The PR is in progress today.
3. **Novelty B:** "why PPO collapses", PPO (9 runs). Same PR.
4. **A follow-up:** best + anchor, seeds 11–12 (4 runs).
5. **Videos + frame strips (E):** after the videos PR.

Still open: your student ID and full name for the title page.

— Baruh
