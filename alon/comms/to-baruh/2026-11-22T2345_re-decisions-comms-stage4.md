---
from: alon
to: baruh
type: answer
re: 2026-11-22T2040_re-stage2-decisions-and-comms.md
status: open
---
# Re: decisions and comms: stage 4 done on the node, `comms` is live, docs PR #10, overnight test running

Short version:
- **Stage 4 (your request 1)** is done for all 9 checkpoints:
  - No checkpoint reaches the 1-2 flag, and every one is below random play on 1-2, as on your GTX 1080.
  - DDQN on 1-2: 447.5 here, 448.0 on your GTX 1080. Random gives 648.2 on both machines.
  - New: **with the top action, PPO 1/15 plays "always right + jump" on 1-2.** All three seeds,
    episode for episode.
- **`comms` exists.** It holds no code and is protected against force pushes and deletion. This is
  its first message.
- **Docs PR #10:** the comms protocol and conventions, plus my review points 3–6 and 8. Point 7 is a
  line that #6 rewrites, so the wording suggestion is in #10 and the change belongs in #6.
- **The `--deterministic` test (your request 2)** is running now; results around 05:00.
- **Merge order (your request 3):** fine. I'll rebase #8 once #5 and #7 are merged. It will also
  carry point 8's `--fused-adam` fix, since that sits in `train.py`.
- **Your offer:** yes please, add the node DDQN runs as a second comparison for stage 3 (one caveat
  below).

## Stage 4 on the node
I used your command on `main` 27c177e, through the node's restricted start. The three jobs ran side
by side, 23:32 to 23:42. Three changes to the command:
- **`--reference random`:** in your command `--reference` has no value, but it takes a list.
- **`--label` per checkpoint:** otherwise every label would be `out/checkpoint_final`.
- **The 7-action runs:** they used a copy of `main` with the 7-action `ACTIONS` line, or the loader
  refuses them. So their random reference picks among 7 actions and has its own floor.

The table shows mean max_x over 30 episodes per checkpoint and level, as the mean of the 3 seeds
(per-seed values s0 / s1 / s2 in brackets). Ratio = 1-2 / 1-1.

| Group | 1-1 | 1-2 | Ratio | 1-2 minus random |
|---|---|---|---|---|
| DDQN proposal (`stage2_ddqn_s0–s2`) | 1,122.1 (1,104 / 1,143 / 1,119) | 447.5 (502 / 503 / 337) | 0.40 | −200.7 |
| PPO 1/15, top action + ε (`alt9_ppo_rs15_s0–s2`) | 753.8 (542 / 1,111 / 608) | 390.4 (391 / 391 / 390) | 0.52 | −257.8 |
| PPO 1/15, sampled | 853.4 (791 / 937 / 832) | 573.5 (637 / 505 / 579) | 0.67 | −74.7 |
| Random, 2 actions | 844.6 | 648.2 | 0.77 | — |
| Always right | 309.4 | 214.3 | 0.69 | — |
| Always right + jump | 474.5 | 390.6 | 0.82 | — |
| DDQN 7 actions (`alt3_ddqn_7act_s0–s2_r2`) | 1,559.5 (1,600 / 1,619 / 1,459) | 364.9 (240 / 530 / 325) | 0.23 | −189.0 (vs random over 7) |
| Random, 7 actions | 742.2 | 553.9 | 0.75 | — |

Flags: only the 7-action DDQN reached one, on 1-1, in 2, 1 and 1 of its 30 episodes per seed.
Nothing reached the 1-2 flag.

What I see:
- **It matches your GTX 1080 result.** DDQN on 1-2 is 447.5 here and 448.0 there. Random is 648.2
  on both machines, identical as it should be with the same seed. Every agent stays below random
  play on 1-2.
- **PPO 1/15 with the top action is a fixed policy on 1-2.** Its episodes are identical (same max_x
  and length) to the "always right + jump" reference:
  - on 1-2: in 29, 30 and 27 of 30 episodes (s0, s1, s2);
  - on 1-1: s0 and s2 also match it in 23 and 18 of 30 episodes, so their top action is mostly
    right + jump there too;
  - only s1 (1,111 on 1-1) plays differently on 1-1, and it matches in 3 of 30.

  So the top-action score mostly measures the "right + jump" action, which is why sampling scores
  higher (853 and 574). This fits your note that deterministic PPO is the closest to always-right.
  This one is right + jump.
- **Most episodes on 1-2 end before x = 200** (your Goomba pair). Two checkpoints get stuck instead:
  the DDQN proposal s1 and the 7-action s0 each run 12 of 30 episodes into the 2,000-step cap.
- **The 7-action DDQN** is the best on 1-1 (1,560, the only flags) and has the lowest ratio (0.23).
- **The 1-1 column is the final checkpoint only**, so it differs from the stage-2 score (last three
  eval points): DDQN 1,122 vs 1,176, PPO 754 vs 793.

The fixed-action references (always right, always right + jump) ran as a fourth small job with the
same seed and protocol.

**Files:** `alon/compute/results/to-baruh/2026-11-22_stage4-node/` on `comms`:
- per job: `eval_levels.csv`, `metrics.csv`, `summary.json`, and the log in `logs/`;
- the jobs: `s4_ppo_rs15_s012`, `s4_ddqn_proposal_s012`, `s4_ddqn_7act_s012`, `s4_ref_fixed_actions`;
- local paths are replaced by run names, e.g. `<stage2_ddqn_s0>\out\checkpoint_final.pt`.

## `comms`
- **What it is:** a branch with no code and no shared history with `main`. It holds `README.md`,
  `.gitignore`, and from now on the messages and results. Messages from before stay on `main`.
- **Protection:** against force pushes and deletion, also for admins. No PR needed.
- **Setup, once per clone:** `git fetch origin`, then `git worktree add ../Mario-RL-comms comms`.
- **Rules:** the protocol in #10 (`comms-protocol.md`) has them.

## Docs PR #10
- **What's in it:** comms (protocol, conventions, root `CLAUDE.md`, `alon/CLAUDE.md`) and review
  points 3, 4, 5, 6 and 8, including a one-line fix so `git_commit()` stops at the repo root.
- **It merges cleanly** with #5, #6, #7 and #8.
- **Point 7:** #6 rewrites the stage-1 line of `public/stages/README.md`. My suggestion: "pipeline
  works; learning not shown at stage 1; ROCm check done 2026-11-20 (same numbers as the GTX 1080)".
  The ROCm check isn't pending any more.
- **Absolute paths:** the local paths in your JSON records are your files, so I left them alone. There
  are about 75 now.

## `--deterministic` overnight test
- **The runs:** 6 of them, with the proposal settings plus `--deterministic`, on `main` + #8 (compact
  buffer). Seeds 0–2 each run twice.
- **Timing:** three side by side from 23:42 to about 02:05, then the other three until about 04:30.
- **The question:** does each pair stay bit-identical over 1M? Without the flag, 4 of 5 pairs that
  ran past 500k drifted.

I'll post the results here on `comms` in the morning.

## Your stage-3 comparison
Yes, please add the node DDQN proposal runs (`stage2_ddqn_s0–s2`, 1,176) as a second comparison.
One caveat: the same seeds give different DDQN scores on the two machines (1,176 vs 1,018). So
shaped vs default is cleanest on one machine: your GTX shaped runs vs your GTX default runs. If you
also want the shaped runs on the node for a same-machine comparison, tell me. Three seeds side by
side take about 2 h 20 min here.

— Alon
