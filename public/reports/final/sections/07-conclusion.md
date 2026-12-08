# Conclusion {#sec:conclusion}

<!-- Rewritten 2026-11-22 (Baruh's agent); updated the same day to the agreed stage-2 settings and the
node main runs; stage 3 and 4 updated 2026-11-23. Numbers from @sec:results (S2 = reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md,
S3m = reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md, S4 = reports/stage-4-generalization/main-node-2026-11-22.md). -->

**RQ1, algorithms.** Double DQN reached 1175.9 ± 91.8 against 793.2 ± 207.7 for PPO (+382.7, CI
[+153.1, +570.2]); every DDQN seed beat every PPO seed, in both PPO evaluation modes and at both reward
scales. Neither completes 1-1 in evaluation; PPO is at the level of random play. This comparison
stays as pre-registered, but with adaptive reward normalisation (novelty B) PPO reaches 1863.2 ±
293.3. With $\gamma$ = 0.9 and minibatch 128 PPO reaches 1922.1, DDQN with 3-step returns and dueling 1770.9,
and over 5M steps PPO reaches 1904.7 and DDQN 1707.6 (@tbl:all).
[[TBD: one closing sentence on DDQN vs PPO, wording by Baruh]]
<!-- src: S2 summary and sections 1-4; reports/stage-6-novelty/main-node-2026-11-27.md section 1;
reports/stage-3-reward-shaping/tuning-2026-11-27.md findings -->

**RQ2, reward shaping.** No detectable difference with 3 seeds on either algorithm: DDQN 832.8 ±
224.3 vs 1018.2 ± 115.2 (−185.3, paired CI [−566.0, +86.3]), PPO 781.3 ± 196.7 vs 793.2 ± 207.7
(−11.9, [−359.5, +372.1]), both within the run-to-run noise, with no reward hacking flagged.
<!-- src: S3m summary; S3p = reports/stage-3-reward-shaping/ppo-node-2026-11-24.md summary; S3 -->

**RQ3, generalization.** No agent transfers: on 1-2 every group mean is below random play. DDQN keeps
40–45% of its 1-1 progress, random play 77%, the 7-action DDQN 23%; top-action PPO
plays a single fixed action. Reward-normalised PPO keeps 21% and is below random on 1-2 too, and training
perturbations of 1-1 (novelty A) gave at most a suggestive gain there.
<!-- src: S4 summary; reports/stage-6-novelty/main-node-2026-11-27.md sections 1 and 2 -->

**Our innovation.** An encoder that predicts the next state lets PPO match the picture on 1-1 with 22 times
fewer trained weights, and an exact plan over small game-memory cells finishes 1-1 in 57 of 90 episodes. A black sky
alone brings four of five agent groups to about random play or below.
<!-- src: experiments/stage-7-innovation/ -->

**Main lesson.** Evaluation design mattered as much as the algorithm: a protocol-matched random
reference decides whether an agent looks like it learned anything, and with three seeds, run-to-run
noise (σ ≈ 200) hides effects smaller than about 240–330.

**Future work.** More seeds for the reward comparison; an encoder trained on many levels. **Imitation
learning** (@sec:bg-imitation) is a direct way to attack the 1-2 gap: behavioural cloning from human
demonstrations of 1-1 could supply the jump timing that our agents learn only partly, and
DAgger [@ross2011], with a human or a trained agent as the expert, would label the states the learner
itself reaches. Demonstrations on 1-2 cannot be used for a zero-shot test, but demonstrations on more
training levels could show whether expert data, rather than reward, is what transfer lacks.
