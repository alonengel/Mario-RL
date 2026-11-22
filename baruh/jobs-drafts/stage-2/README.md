# Stage-2 job drafts (NOT submitted)

Six job files for the stage-2 main runs (DDQN vs PPO, 3 seeds each, 1M agent steps, level 1-1),
written in the job format of `public/docs/agent-instructions/comms-protocol.md` and
`alon/compute/listener-spec-proposed.md`.

**These are drafts. They are deliberately outside `baruh/comms/to-compute/`**: Alon asked for no
job files until his hand tool is ready ("Nothing reads job files yet: please send none until Alon
says that the hand tool is ready"). Two safety catches keep a stray copy from running:
`status: draft` (not a listener status) and `commit: TBD` (not a commit, so the file is rejected).

| File | Algorithm | Seed | Budget | Estimate |
|---|---|---|---|---|
| `ddqn_default_1-1_s0.md` | Double DQN (`train_baseline_ddqn.py`) | 0 | 6h | 2–4.5 h |
| `ddqn_default_1-1_s1.md` | Double DQN | 1 | 6h | 2–4.5 h |
| `ddqn_default_1-1_s2.md` | Double DQN | 2 | 6h | 2–4.5 h |
| `ppo_default_1-1_s0.md` | PPO (`train_ppo.py`, SB3) | 0 | 2h | 25–85 min |
| `ppo_default_1-1_s1.md` | PPO | 1 | 2h | 25–85 min |
| `ppo_default_1-1_s2.md` | PPO | 2 | 2h | 25–85 min |

## What has to happen before sending
1. **Team decisions** in `public/stages/stage-2-dqn-vs-ppo/README.md` ("Decisions for the team"):
   the DDQN epsilon schedule (#1), gamma (#2), action set (#3), budget 1M vs 500k (#4), the
   evaluation protocol (#5), the PPO details (#6), whether DDQN runs may go side by side (#7),
   the PPO evaluation mode (#8) and the PPO reward scale (#9).
   Any change there changes the commands here.
2. **The stage-2 code is merged** (PR from `baruh/stages-0-1` or its successor) and pushed. Put that
   commit's sha in `commit:` of all six files, so all runs use the same code.
3. **Pilots** (stage-2 exit criterion 3): a ≤ 100k-step pilot of each algorithm on the GTX 1080,
   used to re-check the estimates below. PPO's flags must be re-checked against the final
   `python public/project/scripts/train_ppo.py --help` (it was being written when these were made).
4. **Alon says the hand tool is ready.** Then copy each file to
   `baruh/comms/to-compute/YYYY-MM-DDTHHMM_<run-name>.md` (the name format the listener requires),
   set `status: open`, commit and push to `main`. Six files are within the 10-open-jobs limit.
5. Optional check, once it exists: `python alon/compute/listener/jobfile.py <file>`.

## Budget per run (Alon's limit: at most 6 h of awake time per job, no resume)
Measured on the GTX 1080 (this PC):
- Stage-1 pilot: 80.8 agent steps/s overall over 100k steps (130 without updates, 78 while learning).
- Stage-2 check run (`runs/stage-2-dqn-vs-ppo/ddqn_check30k`, 30k steps, linear epsilon, 3 eval
  points x 3 episodes, 2026-11-20): **88.8 training steps/s** (87.0 overall), about 88 steps/s in
  the learning phase (steps 10.7k–29.6k in 215 s), with a concurrent CPU-heavy Python process (the
  PPO pilot) running for part of it, so this is a contended number. Evaluation ran at about 106
  steps/s (720 steps in 6.8 s). Peak VRAM 63 MB. A checkpoint with Adam state is 25.7 MB.
- Evaluation cost scales with episode length: early points are a few seconds; a late point where
  the agent survives 2,000 steps x 10 episodes = 20k steps is about 3 min, so 21 points cost
  somewhere between a few minutes and about 1 h.

| Run | Training at 1M | Evaluation (21 points x 10 episodes) | Total | Fits 6 h? |
|---|---|---|---|---|
| DDQN, node alone (estimate 100–150 steps/s) | 1.9–2.8 h | 5–60 min | ≈ 2–3.8 h | yes |
| DDQN, GTX-1080 speed (80–89 steps/s, measured) | 3.1–3.5 h | 5–60 min | ≈ 3.2–4.5 h | yes |
| DDQN, 3 side by side, CPU-bound (assume 50–60 steps/s) | 4.6–5.6 h | 10–70 min | **≈ 5–6.7 h** | **at risk** |
| PPO, 8 envs (estimate 370–1,140 steps/s) | 15–45 min | 5–40 min | ≈ 25–85 min | yes |

DDQN fits 6 h as long as it trains at about 50 steps/s or more, including evaluation. The flagged
case is running the three DDQN seeds side by side: the emulator, the preprocessing and the
per-step forward pass all run on the CPU in one process per run, so three runs share the CPU and
the GPU queue. Proposal, in order:
1. **Run DDQN one at a time** (the node's current rule until Alon has measured DQN), and send the
   three PPO jobs to fill the other slots.
2. If the pilot on the node is below about 55 steps/s: **500k for all six runs** (decision #4;
   the budget is never cut for one algorithm only). Halves the DDQN time to about 1.5–3 h.
3. **Split/resume is not possible yet.** The listener gives a job no access to an earlier run's
   files, and `train.py` does not save the replay buffer (≈ 3.5 GB) or restart from a checkpoint.
   It would need a `--resume <checkpoint>` flag plus a buffer dump and a listener placeholder for
   an earlier output folder (open question in the listener spec). Not worth it while 1M fits.

A node shut-down ends a run and the listener restarts it from step 0. With 3–4 h per DDQN run on a
PC that is off about half the day, schedule the DDQN jobs early in Alon's day.

## Outputs per run (under `{out}`, kept on the node)
`metrics.csv`, `eval.csv`, `summary.json` (pushed back by the listener), plus the checkpoints:
DDQN `checkpoint_step<N>.pt` at every eval point + `checkpoint_final.pt` (≈ 26 MB each, ≈ 0.55 GB
per run); PPO `checkpoint_step<N>.zip` + `checkpoint_final.zip`. The final stage-2 number is
`summary.json` → `eval.final` (pooled episodes of the last 3 eval points, PROPOSAL).
