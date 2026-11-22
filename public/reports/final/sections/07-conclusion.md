# Conclusion {#sec:conclusion}

<!-- Rewritten 2026-11-22 (Baruh's agent); updated the same day to the agreed stage-2 settings and the
node main runs. Numbers from @sec:results (S2 = reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md, S4). -->

We trained Double DQN and PPO from pixels on Super Mario Bros. 1-1 with a budget of 1M agent
steps, 3 seeds each and a shared evaluation protocol, after testing every open setting with three
seeds. We then tested final checkpoints zero-shot on 1-2; that test is still preliminary, because
it used earlier checkpoints whose PPO arm had an unscaled reward.

**RQ1, algorithms.** Double DQN reached a final mean max-x of 1175.9 ± 91.8, against 793.2 ± 207.7
for PPO (difference +382.7, seed-bootstrap CI [+153.1, +570.2]), and every DDQN seed beat every PPO
seed. The order holds with sampled PPO actions, at both PPO reward scales and on a second GPU.
Neither algorithm completes 1-1 in evaluation, and PPO is at the level of random play. Scaling
PPO's reward by 1/15 removed a policy collapse that hit every seed at the default scale. A 7-action
set lifted DDQN to 1532.9 ± 115.0, a larger effect than the choice of algorithm. PPO is about 4×
cheaper in wall-clock time.
<!-- src: S2 summary and sections 1-4 -->

**RQ2, reward shaping.** Only a 100k-step pilot exists. It does not rank the two rewards. It does
show that an uncapped stall penalty can make an early death the best option for the agent.
[[TBD: stage-3 main-run result.]]

**RQ3, generalization.** No agent transfers. On 1-2, every final checkpoint tested is below random
play. DDQN keeps 45% of its 1-1 progress and random play keeps 77%. Most failures happen at the first
Goomba pair. For those checkpoints, the DDQN–PPO order on 1-2 depends on the PPO evaluation mode.
<!-- src: S4 summary -->

**Main lesson.** Evaluation design and setup details mattered as much as the choice of algorithm.
In a deterministic emulator, the perturbation and a protocol-matched random reference decide
whether an agent looks like it learned anything, and a reward scale or an action set moved the
scores as much as the algorithm did.

**Future work.** A common discount for both algorithms; PPO with the 7-action set; training on
several levels with a control level such as 1-3; a larger budget and sticky actions.
