# Conclusion {#sec:conclusion}

<!-- Rewritten 2026-11-22 (Baruh's agent). Numbers from @sec:results (S2, S4); preliminary settings. -->

We trained Double DQN and PPO from pixels on Super Mario Bros. 1-1 with a budget of 1M agent
steps, 3 seeds each and a shared evaluation protocol. We then tested the final checkpoints
zero-shot on 1-2. All results use stage-2 settings that the team has not yet approved, so they are
preliminary.

**RQ1, algorithms.** Double DQN reached a final mean max-x of 1018.2 ± 115.2, against 641.7 ± 105.9
for deterministic PPO, and every DDQN seed beat every PPO seed. With sampled PPO actions, the gap on
the final checkpoints roughly halves, and PPO sits at the level of random play. Neither algorithm completes
1-1. PPO is about 7× cheaper in wall-clock time.

**RQ2, reward shaping.** Only a 100k-step pilot exists. It does not rank the two rewards. It does
show that an uncapped stall penalty can make an early death the best option for the agent.
[[TBD: stage-3 main-run result.]]

**RQ3, generalization.** No agent transfers. On 1-2, every final checkpoint is below random play.
DDQN keeps 45% of its 1-1 progress and random play keeps 77%. Most failures happen at the first
Goomba pair. The DDQN–PPO order on 1-2 depends on the PPO evaluation mode.

**Main lesson.** Evaluation design mattered as much as the choice of algorithm. In a deterministic
emulator, the evaluation mode, the perturbation and a protocol-matched random reference decide
whether an agent looks like it learned anything.

**Future work.** Ablate decisions 2, 8 and 9 (a common $\gamma$, PPO reward scaling); train on
several levels with a control level such as 1-3; use a larger budget and sticky actions.
