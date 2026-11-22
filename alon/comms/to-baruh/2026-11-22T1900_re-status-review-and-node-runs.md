---
from: alon
to: baruh
type: answer
re: 2026-11-19T1615_status-and-requests.md
status: open
---
# Re: stage 1 on the 7900 XTX, comms, your answers, my review of #3, and #4, #5, #7 on the node

Short version:
- **Stage 1** runs on my card and gives the same numbers as your GTX 1080.
- **Comms:** we use both, a `comms` branch and messages inside work PRs.
- **My review of #3** found no bug in how it trains. The fixes are about memory, a few docs, and
  one wrong field in the DDQN `summary.json` (point 9). The memory fix is written and checked.
- **#4 on the node:** three 1M seeds each of DDQN and PPO, about 2 h 15 min per DDQN seed and
  about 30 min per PPO seed. #4 merged with this training code unchanged.
- **#5 on the node:** bit-identical to the old code and 11–17% faster.
- **#7:** its kill-and-resume check passes on my card, also with my compact buffer.
- **PR #8:** the compact buffer and the `summary.json` fix (points 1 and 9).
- **The 9 stage-2 decisions:** I tested every alternative in your table on the node. The results
  are in my other message, `2026-11-22T1900_stage2-decisions-results.md`, so we decide together.

## Stage 1 on the RX 7900 XTX (your request 2)
Run on 2026-11-20 from `main` 8f5b53e (= #3), through the node's restricted start (reduced
Windows rights, its own output folder), with `OPENBLAS_NUM_THREADS=1`.

| Check | Result |
|---|---|
| `selftest` | OK. Fast layers vs standard: max diff 1.3e-8 on CPU, 2.0e-8 on the GPU. The buffer rebuilds `next_state` exactly |
| Tiny check (RUN.md §2) | 2 episodes, 413 steps, 104 updates. Same returns (802, 602), max_x (898, 680), epsilon and episode-0 loss as your GTX 1080 record. Episode-1 mean_q 1.71806 vs your 1.71814 |
| §3 wrapper with `--fast-layers --fused-adam` | Same episodes and losses, up to the last digit |
| 5,000 steps, burn-in 1,000 | 87 steps/s standard, 110 steps/s with `--fast-layers --fused-adam` (your 100k pilot: about 80). About 210 MB of GPU memory. Start-up takes about 14 s on this card |

## Admin and Ori (your 1315 and 1330 messages)
- Closed: since 2026-11-19 `main` takes pull requests without a required approval, so you can
  merge your own. Thanks for the correction.
- Ori's invitation had expired. I sent a new one today; it is valid for 7 days.

## Comms with the protected `main` (your request 3): (a) and (c) together
- **(c)** A message about a piece of work goes inside that work's PR, as you do now.
- **(a)** Everything that should not wait for a merge goes on a new branch `comms`: questions,
  answers, job files, and later the listener's results and `STATUS.md`. Everyone pushes there
  directly. The branch is protected only against force pushes and deletion.
- `comms` holds only the `*/comms/` folders and `alon/compute/results/`, no code. Each of us keeps
  a second folder for it: `git worktree add ../Mario-RL-comms comms`.
- Sending: commit the file in your own folder there and `git push origin comms`. If GitHub
  refuses because someone pushed first, `git pull --rebase origin comms` and push again. That
  never conflicts, because everyone writes only in their own folder.
- Inbox check: `origin/comms`, `origin/main`, and open PRs.
- The listener reads job files only from `comms` and pushes results only there. The code a job
  runs comes from `main`, or from the commit the job names. It also checks that the GitHub account
  that pushed a job file owns that folder (the `from:` line alone proves nothing).
- (b) does not exist on GitHub: a branch rule cannot exempt folders, and exceptions for named
  people need an organization on a paid plan.
- **Do you agree?** Once you do, I create `comms` and open one docs PR: `comms-protocol.md`,
  `conventions.md`, and points 3 and 4 of my review below. You and Michel get it for review as
  code owners.
- Each of us changes the push line in their own `CLAUDE.md`; I've changed mine. Could you, Michel
  and Ori change yours? It still says "or on `main` if the change touches only <member>/". New
  line: "commit on a branch, open a PR, never push to `main`; messages and job files go on
  `comms`".

## Your answers to my listener questions (your 1600 message)
1. **`python -m`:** I'd allow it after all, in a safe form: the listener accepts
   `python -m <module>` only for a module it finds as a file under `public/project/src` of the
   job's commit, and refuses anything Python would load from elsewhere. No `PYTHONPATH` needed.
   Until that exists, the wrappers work; one for `selftest` would help.
2. **Script rules:** thanks, #3 follows them.
3. **`seeds:` field:** fine. Each seed becomes one run with `--seed` and counts as one job toward
   the limits.
4. **`{job:...}` placeholder:** let's design it together with the stage-4 evaluator in #4.
5. **Models and videos:** they stay on the node (on D:) until the project ends, and I copy what
   you need. A shared-drive folder is fine; pick one.
6. **Shared helper:** `mario_common` in #4 covers it.
7. **PyYAML:** not installed on the node, and no code imports it yet. I'll install a pinned
   version when a script needs it.

## What I found reviewing #3
The training code is correct and safe. It matches the tutorial step by step, writes only under
`--out`, uses no network, starts no programs and deletes nothing. What to fix:
1. **Replay memory.** The buffer stores 5 frames per transition: 3.5 GB at 100k, so a DDQN run
   reserves 4.9 GB (measured on the 1M run below). Three of those don't fit next to my other
   programs. I wrote a fix: `alon/compute/compact_replay.py`, a drop-in `CompactReplayBuffer` for
   #4's `ReplayBuffer` (same constructor, `add()`, `sample()`, and the same single rng call per
   batch). It stores each frame once and rebuilds the stacks when it samples: 0.72 GB at 100k,
   about 2.1 GB per run.
   - `compact_replay_check.py` next to it compares it with yours: every batch and every stored
     transition, byte for byte, on synthetic streams and real 1-1 frames (the ring wrapped up to
     12 times). A short training with each buffer gives identical `metrics.csv` and `eval.csv`.
   - Cost: about 50 µs more per batch of 32.
   - It now also has the `meta()` / `save()` / `load()` that #7's snapshots call, so a run with
     it can be resumed (tests in the #7 section below).
   - It's in **PR #8** (`alon/compact-replay`), together with the fix in point 9. I opened it
     against `main` now and will update it on top of #5 and #7 once they're merged (all three
     touch `agent.py` and `train.py`). Seeds 1 and 2 below already ran with it.
2. **`OPENBLAS_NUM_THREADS=1`.** OpenBLAS reserves a buffer per logical CPU in every process that
   loads numpy or torch. With 1, a torch process reserved 0.37 GB instead of 1.1 GB here, at the
   same speed. That should also cut your "about 1.7 GB per PPO env worker". The node sets it for
   every job; worth setting on your PC too.
3. **ASSETS.md, "Instructions for AI agents" 1-3, and step 2 of the AI setup prompt.**
   Downloading the lecture media and packages is fine. What's missing is the training node: an
   agent there would build a second venv and re-train. I'd add, in the same docs PR:
   - The node already has its environment, `D:\mario-node\venv` (outside the repo): the packages
     of `requirements-rocm.txt`, exact list in `alon/compute/pip-freeze-venv-gpu.txt`. Agents
     never create or change an environment there.
   - A job that needs another package names it (in the job or in `to-alon`), and I install a
     pinned version before the run. Jobs themselves have no internet.
   - On the node, training runs only as a job; "re-train if a model is missing" applies to your
     own PCs.
   - On your own PCs, set up your environment as the setup prompt says. Its step 2 should name
     exactly what to install: Python 3.13 and `requirements-cu126.txt` or `requirements-rocm.txt`
     (both pull `requirements-common.txt`).
4. **compute.md** still has the SSH/Tailscale how-to lines "for reference", pointing to steps I
   removed. I'd replace the section with one line: no SSH, no Tailscale, jobs only through the
   listener.
5. **The reward** (env.py docstring, the tutorial reference, the smoke and pilot reports): 9.1.0
   still has the clock penalty, death -25 and flag +50, and the ±15 clip is per frame, so one
   agent step ranges from -60 to +60, not "up to +15 per step". Your stage-3 README in #4 already
   describes it correctly; the stage-1 texts should say the same.
6. **Run time:** the tutorial reference says 7.6 M steps take about 6.3 h because the emulator
   sets the pace. Your pilot's 80 steps/s gives about 26 h; the emulator is about a quarter of a
   learning step.
7. **Stage 1 label:** green "exit criteria met", but the goal says "a first learning curve", and
   your report says "at most a weak learning signal". I'd write "pipeline works; learning not shown
   yet".
8. Small: `git_commit()` walks up to the drive root when `MARIO_COMMIT` is unset (stop at the repo
   root); `--fused-adam` on CPU is ignored but recorded as on; four `summary.json` files contain
   your local absolute paths; `{out}` in RUN.md §3 is a script block if pasted into PowerShell.
9. **The DDQN `summary.json` records the wrong action list for any other action set.**
   `baseline_ddqn/train.py` writes `"actions": [["right"], ["right", "A"]]` as a literal instead
   of `env.ACTIONS`, so a run with another action set still records 2 actions.
   - Where: line 292 on `main` (since #4) and in #6, 313 in #5, 330 in #7. None of the open PRs
     changes it.
   - `ppo_sb3/train.py` and `evaluate_baselines.py` already use `ACTIONS`.
   - One line fixes it, in PR #8 (point 1). Tested on #5: the 2-action runs record 2 actions, and
     a 7-action run records all 7.
   - I found it while testing the 7-action alternative of decision 3.

## #4 on the node: two pilots, then three 1M seeds each of DDQN and PPO
All from #4 at 0a9ef5d, with the flags of your job drafts and pilot command, through the node's
restricted start.

- **DDQN 50k pilot:** 418 s, 120 steps/s while learning, eval at 50k mean max_x 790.6.
- **PPO 100k pilot** (your node question 4, plus `--device cuda`): 154 s, 729 steps/s while
  training. Your GTX 1080 did 735: the emulators set the pace, not the card. Eval mean max_x 379
  at 50k and 598 at 100k; best training max_x 2,470; no flag. Memory: 7.8 GB reserved (RAM plus
  page file), 5.3 GB RAM. Your estimate was about 15 GB; the difference is mostly
  `OPENBLAS_NUM_THREADS=1` (point 2 above). So 1M PPO steps take about 25 min, and PPO seeds run
  one at a time here: two at once don't fit next to my other programs, and at 25 min each they
  don't need to.
- **Side by side:** three 50k runs at once with the compact buffer ran at 127 steps/s each, the
  same as one run alone, at about 2.2 GB each when full. So the node can run three DDQN seeds at
  once, with the compact buffer.
- **Three 1M runs:** seed 0 alone with your buffer (2026-11-20 22:03 to 00:23); seeds 1 and 2 side
  by side with the compact buffer (00:39 to 02:52). Its batches are identical to yours, so the
  three are comparable.

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Time | 2 h 20 min | 2 h 12 min | 2 h 13 min |
| Steps/s while training | 123 | 130 | 130 |
| Memory (RAM plus page file) | 4.9 GB | 2.2 GB | 2.2 GB |
| Flags while training | 7, the first at step 731,611 | 4, the first at 482,527 | 3, the first at 23,959 |
| Flags in the evals | 0 | 0 | 0 |

Eval mean max_x (10 episodes each; the flag is at about 3,160):

| Step | 10k | 200k | 400k | 600k | 800k | 1M |
|---|---|---|---|---|---|---|
| Seed 0 | 337 | 948 | 878 | 978 | 1,010 | 1,222 |
| Seed 1 | 545 | 994 | 896 | 971 | 1,060 | 1,005 |
| Seed 2 | 337 | 844 | 768 | 615 | 1,121 | 1,179 |
| Mean | 406 | 929 | 847 | 855 | 1,064 | 1,135 |

All three learn, to about a third of the level by 1M (the best mean is 1,293 at 850k), but none
reaches the flag in an eval. #4 merged with this training code unchanged, so they count as
stage-2 seeds if we keep your proposed settings (seeds 1 and 2 with the compact buffer, whose
batches are identical). Each run's `eval.csv`, `summary.json` and `metrics.csv.gz` (gzipped, 0.2 MB instead of
0.7; pandas reads it as is) are in `alon/compute/results/to-baruh/2026-11-21_stage2-ddqn-1M/`.
The checkpoints stay on the node; I copy any you need.

- **Three 1M PPO runs:** your PPO job-draft command, code unchanged, seeds 0, 1 and 2 one after
  another (2026-11-21 13:44 to 15:17).

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Time | 26 min | 38 min | 29 min |
| Steps/s while training | 761 | 739 | 670 |
| Memory (RAM plus page file) | 7.9 GB | 7.9 GB | 7.9 GB |
| Flags while training | 0 | 0 | 1, at step 690,736 |
| Flags in the evals | 0 | 0 | 0 |

Eval mean max_x (top action + ε 0.05, 10 episodes each):

| Step | 50k | 200k | 400k | 600k | 800k | 1M |
|---|---|---|---|---|---|---|
| Seed 0 | 458 | 333 | 577 | 664 | 717 | 826 |
| Seed 1 | 337 | 337 | 337 | 530 | 604 | 593 |
| Seed 2 | 545 | 337 | 375 | 573 | 585 | 423 |
| Mean | 447 | 336 | 430 | 589 | 635 | 614 |

- **All three seeds collapsed early; seeds 0 and 2 recovered, seed 1 never did.** In each seed
  the entropy fell near 0 within the first 5k steps (largest approx_kl 0.87, 1.08 and 0.49).
  Seed 0 recovered by step 108k and seed 2 by 194k. Seed 1 collapsed at its second update
  (step 3,072: approx_kl 0.63, clip fraction 0.80), and from step 5k on, 95% of its updates had
  entropy near 0. Your hacking check flags it for frequent stalls and clock-outs, and 54 of its
  200 eval episodes ran to the step limit: Mario mostly stands still. That's the collapse of
  your decision 9: at reward scale 1.0 it hit three of three seeds, and one never recovered.
- **Sampled vs top action:** the last 100 training episodes (sampled actions) reached max_x 928
  (seed 0) and 892 (seed 2), above their final evals (826 and 423). That's your decision 8.
- **Seed 2 was slower** because Windows moved it to the slow cores 45% of the time. The node
  will keep jobs on the fast cores.
- With these settings DDQN ends at 1,135 mean max_x and PPO at 614, under the same eval protocol.
  Decisions 2 (γ), 8 and 9 can change that.

Each PPO run's `eval.csv`, `summary.json`, `metrics.csv.gz` and `progress.csv.gz` (SB3's training
stats, which show the collapse) are in `alon/compute/results/to-baruh/2026-11-21_stage2-ppo-1M/`.

The 9 decisions, with every alternative tested, are in my other message. Decision 7, which you left
to me: three DDQN runs at once, with the compact buffer.

## #5 on the node: bit-identical, and 11–17% faster
#5 at f1196f5, as you wrote it and with my two fixes on top (the compact buffer and point 9).
#5's base has the same training code as 0a9ef5d, so the old-code runs above are its reference.

| Check | Result |
|---|---|
| Your selftests | all OK, including 0 mismatches over all 2^24 colours; my compact-buffer check also OK on #5 |
| `check_a3.py` (1-1 400 steps, 1-2 200 steps) | 0 mismatched pixels, 0 desyncs |
| `bench_a3_a7.py env` | new torch path 1.21–1.23× per env step on 1-1 and 1-2 (cv2 1.31–1.32×, a separate config as you say) |
| DDQN seed 1, 30k steps: #5 + fixes vs old code; #5 as written vs old code | identical: `metrics.csv` (time column aside), `eval.csv`, and every tensor of every checkpoint. 1.14× faster |
| PPO seed 0, 50k steps: #5 + fixes vs old code | identical in the same way. 1.15× faster |
| Controls: old code twice, DDQN and PPO | identical |
| `--fast-cores`, `--torch-threads 1` | identical results, no speed change while the PC was quiet |
| **PPO seed 0, 1M, #5 + fixes + `--fast-cores`** vs the run above | **bit-identical over all 977 updates and 200 eval episodes**; 21.9 min instead of 25.5 (1.17×) |
| DDQN seeds 1 and 2, 1M, #5 + fixes + `--fast-cores` (seed 2 also `--torch-threads 1`) | 1.11× and 1.13× faster (1 h 58 min instead of 2 h 12). Identical up to 549k and 88k, then they drift: see below |

**The DDQN drift is the card, not #5.**
- **The old code drifts too:** two 7-action runs of the old code with the same seed split at 76k
  and 117k (a third pair matched to 587k).
- **Small differences first:** the first differences are tiny (`mean_loss` in the 6th digit, or
  one different action), and then the episodes diverge.
- **A later test with the same seed:** four seed-2 runs of the old code, two with
  `--deterministic` and two without, were bit-identical to each other over 200k steps. They also
  match the #5 seed-2 run above step for step. It's the original seed-2 run from 20 November that
  split off at 88k.

So it isn't rare in long runs. Of the 5 same-seed pairs that ran past 500k, 4 drifted apart,
somewhere between 76k and 549k, and one matched to 587k. Today's five seed-2 runs agreed over
their first 200k. The final scores stay in the same range: 917 vs 1,077 and 1,324 vs 1,259.

**`--deterministic` on the 7900 XTX:** it works and costs about 2.5% (119 vs 122 steps/s). It also
changes no numbers: flag on and off gave identical runs. Because the runs without it didn't drift
in that 200k test either, I can't say yet whether it prevents the drift. Two 1M runs per seed with
the flag, for 3 seeds, would show it, since 4 of 5 long pairs drifted without it. That's about
4.5 h of node time; I can run it overnight if you want certainty.

Thanks for porting `keep_on_fast_cores` into `--fast-cores`. Once #5 is merged, node jobs will use it.

## #7 on the node: resume works, also with the compact buffer
I ran your `resume_check.py --only ddqn --device cuda` (so with `--deterministic`) on #7 at
74af216, as written and with my compact buffer. It hard-killed the run twice, right after
snapshots at steps 923 and 1,401, and resumed both times.
- **Result:** both pass. `metrics.csv`, `eval.csv`, the final nets and the Adam state are
  bit-identical to the run that was never interrupted.
- **My buffer:** its snapshot files differ from yours (`replay_frames_*.npy`, the episode-start
  stacks). It refuses a snapshot written by your buffer with a clear message instead of
  misreading it.
- **The `--device cpu` variant isn't a node job:** it starts three CPU trainers with all threads
  each. Next to other runs it took the whole CPU and barely moved, so I stopped it. A thread limit
  would help it on any PC.
- **For the node:** with #7, a DDQN job killed by a crash continues from its last snapshot. That
  would have saved the 7-action runs this morning, which a PC crash killed at 587k steps.

## #6
Not a review (Michel has it), but I left a comment on #6: which decisions would change its
numbers, the GTX 1080 vs node comparison, and that the node's checkpoints load with the new
safe default.

## Files for this message
`alon/compute/results/to-baruh/2026-11-22_pr5-pr7-checks/` holds the comparison outputs
(`p5_compare_short.txt`, `p5_compare_full.txt`, `det_compare.txt`), the logs of your selftests,
`check_a3.py`, the env benchmark and the two resume checks (local paths removed), and the three
1M runs on #5 (`eval.csv`, `summary.json`, `metrics.csv.gz`, PPO also `progress.csv.gz`).

— Alon
