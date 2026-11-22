# 7. Conclusion

> **Skeleton (2026-11-20, updated 2026-11-21, Baruh's agent).** Target length 0.5 page (outline §3.6). One sentence per
> research question, the most important lesson, future work. Fill only from Sections 5–6; every
> `[[TBD]]` must be resolved by the main runs.

**Task recap (1–2 sentences).** We trained agents to play Super Mario Bros. level 1-1 from pixels
(4 stacked 84 × 84 grayscale frames, actions {right, right+A}, gym-super-mario-bros 9.1.0) with
Double DQN and PPO under the same budget of [[TBD: 1M]] agent steps and 3 seeds each, compared the
default reward with a shaped reward, and tested the agents zero-shot on level 1-2.

**RQ1 — Double DQN vs PPO (stage 2).** [[TBD: one sentence: which algorithm reached the higher final
evaluation max x / completion rate on 1-1, by how much (mean ± std over 3 seeds), and how they
compare with the random reference under the same protocol.]] *State at drafting time (do not
submit as is):* PPO, 3 seeds: final evaluation max x 641.7 ± 105.9, no completion, below the random
reference under the same protocol (828.7); Double DQN, 1 seed: 1,147.6, 1 completion in 30. With 8
environments PPO trains 8–10× faster per wall-clock hour on our hardware (Table 5.3), so the
per-step and per-hour rankings may differ.

**RQ2 — Reward shaping (stage 3).** [[TBD: one sentence: did the shaped reward reach x = 1000 / the
flag in fewer agent steps than the default reward, and did the hacking checks find any exploit.]]

**RQ3 — Generalization to 1-2 (stage 4).** [[TBD: one sentence: zero-shot max x on 1-2 relative to
1-1 and to the random reference gap (random: 828.7 → 652.1 under the evaluation protocol).]]

**Main lesson (draft, from what is already measured).** Evaluation design mattered as much as the
algorithm: the deterministic emulator makes greedy evaluation a single sample, PPO's deterministic
policy scored below random play in all three seeds while its sampled training-time policy was well
above it, and the unscaled 9.1.0 reward made PPO's first updates collapse in every seed (all
recovered at 1M steps; one shaped 100k pilot did not). [[TBD: confirm or replace once the DDQN
seeds and the stage-3/4 results are in.]]

**Future work.** Longer training (the literature uses 10× more frames); a larger action set
(`SIMPLE_MOVEMENT`, with NOOP and left); sticky actions for evaluation (Machado et al., 2018);
prioritized replay for the DQN; a curriculum over several levels to improve transfer; reward and
value normalisation for PPO as a tuned option. [[TBD: trim to the 2–3 items the results motivate.]]
