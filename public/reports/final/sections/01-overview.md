# Overview {#sec:overview}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, condensed 2026-11-21.
Every number has a src note; anything not measured yet is a visible [[TBD: ...]].
Citations: [@key] -> ../references.md (same keys in ../references.bib). -->

## Goal and motivation {#sec:goal}
We train agents to play level 1-1 of *Super Mario Bros.* (NES, 1985) from raw pixels in the
`gym-super-mario-bros` 9.1.0 environment [@kauten2018], then test zero-shot on level 1-2.
Platformers are a hard test for deep reinforcement learning (RL): the agent sees only pixels, the
goal (the flag, about 3,100 x-pixels away) is sparse, and one mistake ends the episode. Such
properties made Atari a benchmark [@bellemare2013; @mnih2015], and Mario adds a natural
generalization test because its mechanics return on new levels [@cobbe2019; @kirk2023]. We ask:
<!-- src: flag at x ~3,100: stages/stage-3-reward-shaping/README.md; best training max_x 3,161 in
runs/stage-2-dqn-vs-ppo/main-gtx1080/*/summary.json -->

1. **Algorithm.** With the same step budget, does Double DQN [@vanhasselt2016] or PPO
   [@schulman2017] learn 1-1 better, and more reliably across seeds?
2. **Reward.** Does a shaped reward learn faster than the default one without reward hacking?
3. **Generalization.** Do agents trained on 1-1 transfer to 1-2, an underground level with a
   different palette and layout?

## Scope {#sec:scope}
Level 1-2 is never used for training, tuning or checkpoint selection. Actions are {right, right+A},
as in the PyTorch Mario tutorial [@feng2020]. Each run gets 1M agent steps (4M frames; DQN used 50M
per Atari game [@mnih2015]), three seeds per configuration, on consumer GPUs. Success is completion
and x-progress, never the training return, and every seed is reported, because even random play's
mean max-x ranges from 558.2 to 793.9 across three seeds [@henderson2018; @agarwal2021].
<!-- src: reports/stage-1-baseline/baselines-and-pilot.md (Random s0-s2, 30 episodes each) -->

The work ran in four experimental **stages**: (1) non-learning baselines and the DDQN port,
(2) DDQN vs PPO, (3) reward shaping and tuning, (4) zero-shot transfer; stage 6 added two novelty studies and stage 7 our innovation. The stage-2 protocol
fixes its open settings as nine numbered **decisions** (for example decision 2, the DDQN discount);
each alternative was tested with three seeds before the team fixed them.
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (decisions 1-9, decided 2026-11-22);
reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md; reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md -->

## Contributions {#sec:contributions}
1. **A reproducible port** of the tutorial's Double DQN to the current stack (Gymnasium 1.x, the
   9.1.0 reward, correct truncation handling), with self-tests, and the finding that the
   tutorial's printed numbers come from an untrained policy (@sec:bg-mario).
2. **A controlled DQN-vs-PPO comparison** on 1-1 with a one-change-at-a-time sensitivity study
   (@sec:res-stage2, @sec:res-tuning): Double DQN is ahead with every seed.
   <!-- src: reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md (summary, sections 1-3) -->
3. **A reward-shaping study on both algorithms** (@sec:res-shaping): no detectable difference with
   3 seeds, no reward hacking flagged.
   <!-- src: reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md and ppo-node-2026-11-24.md (summaries) -->
4. **A zero-shot 1-1 → 1-2 test** read against random play: every group mean is below random on 1-2
   (@sec:res-gen).
   <!-- src: reports/stage-4-generalization/main-node-2026-11-22.md (summary) -->
5. **Two novelty studies** (@sec:res-novelty): adaptive reward normalisation turns collapsed PPO into
   a strong 1-1 agent, which still does not transfer to 1-2.
   <!-- src: reports/stage-6-novelty/main-node-2026-11-27.md (summary) -->
6. **A study of the state itself** (@sec:res-innovation): an encoder that predicts the next state, exact
   planning on small state spaces, and a test that changes only the level's look.
