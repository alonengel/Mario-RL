# Conclusion {#sec:conclusion}

<!-- Rewritten 2026-11-22 (Baruh's agent); updated the same day to the agreed stage-2 settings and the
node main runs; stage 3 and 4 updated 2026-11-23. Numbers from @sec:results (S2 = reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md,
S3m = reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md, S4 = reports/stage-4-generalization/main-node-2026-11-22.md). -->

We trained Double DQN and PPO from pixels on Super Mario Bros. 1-1 with a budget of 1M agent
steps, 3 seeds each and a shared evaluation protocol, after testing every open setting with three
seeds. We then compared a shaped with the default reward for DDQN on one GPU, and tested the final
checkpoints zero-shot on 1-2.

**RQ1, algorithms.** Double DQN reached a final mean max-x of 1175.9 ± 91.8, against 793.2 ± 207.7
for PPO (difference +382.7, seed-bootstrap CI [+153.1, +570.2]), and every DDQN seed beat every PPO
seed, with sampled PPO actions, at both PPO reward scales and on a second GPU. Neither completes
1-1 in evaluation, and PPO is at the level of random play. Scaling PPO's reward by 1/15 removed a
policy collapse; a 7-action set lifted DDQN to 1532.9 ± 115.0, more than the choice of algorithm.
<!-- src: S2 summary and sections 1-4 -->

**RQ2, reward shaping (preliminary).** We found no evidence that our shaped reward helps DDQN. It
scored 832.8 ± 224.3 against 1018.2 ± 115.2 for the default reward, a gap of −185.3 (paired CI
[−566.0, +86.3]). The gap rests mostly on one seed and is within the run-to-run noise of 13 DDQN
runs with one setting. Neither reward completes 1-1 reliably, and no reward hacking was flagged.
A PPO pilot showed that an uncapped stall penalty can make an early death the best option.
<!-- src: S3m summary; S3 -->

**RQ3, generalization.** No agent transfers. On 1-2, every agent is below random play, on both GPUs.
DDQN keeps 40–45% of its 1-1 progress and random play keeps 77%. The best agent on 1-1 (7 actions)
keeps 23%. PPO's top-action policy plays a single fixed action on 1-2, so the DDQN–PPO order there
depends on the PPO evaluation mode. The shaped reward does not change transfer.
<!-- src: S4 summary -->

**Main lesson.** Evaluation design and setup details mattered as much as the algorithm: a
protocol-matched random reference decides whether an agent looks like it learned anything, and with
three seeds, run-to-run noise (σ ≈ 200) hides effects smaller than about 240–320.

**Future work.** A common discount for both algorithms; PPO with 7 actions; more seeds for the
reward comparison; training on several levels with a control level such as 1-3.
